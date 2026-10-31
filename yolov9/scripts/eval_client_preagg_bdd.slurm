#!/bin/bash
#SBATCH --job-name=c2b_client_bdd_eval
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-${YOLOV9_REPO}}"
CONDA_SH="${CONDA_SH:-${CONDA_ROOT}/etc/profile.d/conda.sh}"
CONDA_ENV="${CONDA_ENV:-yolov9}"
RUN_TAG="${RUN_TAG:-nano4_h200_50e_b192_8gpu}"
RUN_ROOT="${RUN_ROOT:-fed_c2b_runs/${RUN_TAG}}"
EVAL_ROOT="${EVAL_ROOT:-${RUN_ROOT}/client_preagg_bdd_eval}"
VAL_BATCH="${VAL_BATCH:-128}"
IMG_SIZE="${IMG_SIZE:-640}"
DEVICE="${DEVICE:-0}"

cd "$REPO_ROOT"
source "$CONDA_SH"
conda activate "$CONDA_ENV"
mkdir -p "$EVAL_ROOT/logs"

python - <<'PY'
import torch, numpy, cv2
print('[env] torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'cuda_count', torch.cuda.device_count())
print('[env] numpy', numpy.__version__, 'cv2', cv2.__version__)
PY

eval_one() {
  local exp="$1"
  local round="$2"
  local client="$3"
  local weight="${RUN_ROOT}/${exp}/client_weights/c2b_${RUN_TAG}_${exp}_client${client}_round${round}/weights/best.pt"
  local out_name="${exp}_client${client}_round${round}_best"
  local log="${EVAL_ROOT}/logs/${out_name}.txt"
  if [[ ! -f "$weight" ]]; then
    echo "[missing] $weight" | tee "$log"
    return 0
  fi
  echo "===== CLIENT BDD eval ${exp} client${client} round${round} best.pt =====" | tee "$log"
  echo "weights=${weight}" | tee -a "$log"
  python val_dual.py \
    --data "data/c2b_${exp}_val.yaml" \
    --weights "$weight" \
    --img "$IMG_SIZE" \
    --batch "$VAL_BATCH" \
    --device "$DEVICE" \
    --project "$EVAL_ROOT/${exp}" \
    --name "$out_name" \
    --exist-ok 2>&1 | tee -a "$log"
}

for r in 0 1 2 3 4; do
  for c in 0 1 2; do
    eval_one size "$r" "$c"
  done
done

for exp in random balanced; do
  for r in 0 1 2 3 4 5; do
    for c in 0 1 2; do
      eval_one "$exp" "$r" "$c"
    done
  done
done

echo "All pre-aggregation client BDD evaluations completed."
