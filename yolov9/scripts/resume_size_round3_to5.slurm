#!/bin/bash
#SBATCH --job-name=c2b_size_resume_r3to5
#SBATCH --partition=8gpus
#SBATCH --nodes=3
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=96
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-${YOLOV9_REPO}}"
USE_SIF="${USE_SIF:-1}"
SIF="${SIF:-${HOME_ROOT}/yolo9t2_ngc2306_20241226.sif}"
CONTAINER_CMD="${CONTAINER_CMD:-singularity}"
BIND_PATHS="${BIND_PATHS:-${HOME_ROOT}:${HOME_ROOT},${WORK_ROOT}:${WORK_ROOT}}"
SIF_PYDEPS="${SIF_PYDEPS:-${HOME_ROOT}/sif_pydeps}"

export RUN_TAG="${RUN_TAG:-nano4_h200_50e_b192_8gpu}"
export RUN_ROOT="${RUN_ROOT:-fed_c2b_runs/${RUN_TAG}}"
export EXPERIMENTS="size"
export EPOCHS="${EPOCHS:-50}"
export BATCH="${BATCH:-192}"
export VAL_BATCH="${VAL_BATCH:-128}"
export WORKERS="${WORKERS:-8}"
export IMG_SIZE="${IMG_SIZE:-640}"
export CFG="${CFG:-models/detect/yolov9-c.yaml}"
export PRETRAIN="${PRETRAIN:-${REPO_ROOT}/yolov9-c.pt}"
export WANDB_PROJECT_PREFIX="${WANDB_PROJECT_PREFIX:-c2b_yolov9}"
export WANDB_MODE="${WANDB_MODE:-online}"
export DEVICE="${DEVICE:-0,1,2,3,4,5,6,7}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
export PYTHONPATH="${SIF_PYDEPS}:${PYTHONPATH:-}"
export SINGULARITYENV_PYTHONPATH="$PYTHONPATH"
export APPTAINERENV_PYTHONPATH="$PYTHONPATH"

cd "$REPO_ROOT"
EXP_NAME="size"

run_in_container() {
  if [[ "$USE_SIF" == "1" ]]; then
    "$CONTAINER_CMD" exec --nv -B "$BIND_PATHS" "$SIF" "$@"
  else
    "$@"
  fi
}

need_file() {
  if [[ ! -s "$1" ]]; then
    echo "ERROR: missing required file: $1" >&2
    exit 1
  fi
}

# We completed rounds 0,1,2 and have global_round_3.pt.
need_file "${RUN_ROOT}/${EXP_NAME}/global_round_weights/global_round_3.pt"
need_file "${RUN_ROOT}/${EXP_NAME}/client_weights/c2b_${RUN_TAG}_${EXP_NAME}_client0_round3/weights/best.pt"
need_file "${RUN_ROOT}/${EXP_NAME}/client_weights/c2b_${RUN_TAG}_${EXP_NAME}_client2_round3/weights/best.pt"

mkdir -p "$RUN_ROOT/${EXP_NAME}"

echo "========== Resume ${EXP_NAME}: complete total 5 rounds =========="
echo "RUN_TAG=${RUN_TAG}"
echo "RUN_ROOT=${RUN_ROOT}"
echo "Step 1: rerun only client1 round3 from global_round_3.pt"

# Remove only the incomplete client1 round3 output. Keep client0/client2 round3.
rm -rf "${RUN_ROOT}/${EXP_NAME}/client_weights/c2b_${RUN_TAG}_${EXP_NAME}_client1_round3"

if [[ "$USE_SIF" == "1" ]]; then
  srun --exclusive -N 1 --ntasks=1 --gpus-per-task=8 --cpus-per-task="${SLURM_CPUS_PER_TASK:-96}" \
    --kill-on-bad-exit=1 \
    "$CONTAINER_CMD" exec --nv -B "$BIND_PATHS" "$SIF" \
    bash scripts/run_c2b_client.sh "$EXP_NAME" 1 3
else
  srun --exclusive -N 1 --ntasks=1 --gpus-per-task=8 --cpus-per-task="${SLURM_CPUS_PER_TASK:-96}" \
    --kill-on-bad-exit=1 \
    bash scripts/run_c2b_client.sh "$EXP_NAME" 1 3
fi

need_file "${RUN_ROOT}/${EXP_NAME}/client_weights/c2b_${RUN_TAG}_${EXP_NAME}_client1_round3/weights/best.pt"

echo "Step 2: aggregate round3 -> global_round_4.pt"
rm -f "${RUN_ROOT}/${EXP_NAME}/global_round_weights/global_round_4.pt"
if [[ "$USE_SIF" == "1" ]]; then
  srun -N 1 --ntasks=1 --gpus-per-task=1 --cpus-per-task=8 --kill-on-bad-exit=1 \
    "$CONTAINER_CMD" exec --nv -B "$BIND_PATHS" "$SIF" \
    bash scripts/run_c2b_aggregate.sh "$EXP_NAME" 3
else
  srun -N 1 --ntasks=1 --gpus-per-task=1 --cpus-per-task=8 --kill-on-bad-exit=1 \
    bash scripts/run_c2b_aggregate.sh "$EXP_NAME" 3
fi
need_file "${RUN_ROOT}/${EXP_NAME}/global_round_weights/global_round_4.pt"

echo "Step 3: run round4 for clients 0,1,2 from global_round_4.pt"
for CLIENT in 0 1 2; do
  rm -rf "${RUN_ROOT}/${EXP_NAME}/client_weights/c2b_${RUN_TAG}_${EXP_NAME}_client${CLIENT}_round4"
  if [[ "$USE_SIF" == "1" ]]; then
    srun --exclusive -N 1 --ntasks=1 --gpus-per-task=8 --cpus-per-task="${SLURM_CPUS_PER_TASK:-96}" \
      --kill-on-bad-exit=1 \
      "$CONTAINER_CMD" exec --nv -B "$BIND_PATHS" "$SIF" \
      bash scripts/run_c2b_client.sh "$EXP_NAME" "$CLIENT" 4 &
  else
    srun --exclusive -N 1 --ntasks=1 --gpus-per-task=8 --cpus-per-task="${SLURM_CPUS_PER_TASK:-96}" \
      --kill-on-bad-exit=1 \
      bash scripts/run_c2b_client.sh "$EXP_NAME" "$CLIENT" 4 &
  fi
done
wait

for CLIENT in 0 1 2; do
  need_file "${RUN_ROOT}/${EXP_NAME}/client_weights/c2b_${RUN_TAG}_${EXP_NAME}_client${CLIENT}_round4/weights/best.pt"
done

echo "Step 4: aggregate round4 -> global_round_5.pt"
rm -f "${RUN_ROOT}/${EXP_NAME}/global_round_weights/global_round_5.pt"
if [[ "$USE_SIF" == "1" ]]; then
  srun -N 1 --ntasks=1 --gpus-per-task=1 --cpus-per-task=8 --kill-on-bad-exit=1 \
    "$CONTAINER_CMD" exec --nv -B "$BIND_PATHS" "$SIF" \
    bash scripts/run_c2b_aggregate.sh "$EXP_NAME" 4
else
  srun -N 1 --ntasks=1 --gpus-per-task=1 --cpus-per-task=8 --kill-on-bad-exit=1 \
    bash scripts/run_c2b_aggregate.sh "$EXP_NAME" 4
fi
need_file "${RUN_ROOT}/${EXP_NAME}/global_round_weights/global_round_5.pt"

echo "Step 5: final BDD eval on global_round_5.pt"
rm -rf "${RUN_ROOT}/${EXP_NAME}/bdd_eval/global_round_5"
if [[ "$USE_SIF" == "1" ]]; then
  srun -N 1 --ntasks=1 --gpus-per-task=1 --cpus-per-task=8 --kill-on-bad-exit=1 \
    "$CONTAINER_CMD" exec --nv -B "$BIND_PATHS" "$SIF" \
    bash scripts/run_c2b_eval.sh "$EXP_NAME" "${RUN_ROOT}/${EXP_NAME}/global_round_weights/global_round_5.pt"
else
  srun -N 1 --ntasks=1 --gpus-per-task=1 --cpus-per-task=8 --kill-on-bad-exit=1 \
    bash scripts/run_c2b_eval.sh "$EXP_NAME" "${RUN_ROOT}/${EXP_NAME}/global_round_weights/global_round_5.pt"
fi

echo "Resume complete: ${RUN_ROOT}/${EXP_NAME}/global_round_weights/global_round_5.pt"
