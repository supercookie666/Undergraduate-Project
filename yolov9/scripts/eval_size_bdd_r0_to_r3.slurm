#!/bin/bash
#SBATCH --job-name=c2b_size_bdd_r1r3
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --time=04:00:00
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
export IMG_SIZE="${IMG_SIZE:-640}"
export VAL_BATCH="${VAL_BATCH:-128}"
export DEVICE="${DEVICE:-0}"
export WANDB_MODE=disabled
export PYTHONPATH="${SIF_PYDEPS}:${PYTHONPATH:-}"
export SINGULARITYENV_PYTHONPATH="$PYTHONPATH"
export APPTAINERENV_PYTHONPATH="$PYTHONPATH"

cd "$REPO_ROOT"
EXP_NAME=size
OUT_BASE="${RUN_ROOT}/${EXP_NAME}/bdd_eval_round_sweep"
mkdir -p "$OUT_BASE"

run_eval() {
  local label="$1"
  local weights="$2"
  if [[ ! -s "$weights" ]]; then
    echo "[skip] ${label}: missing weights ${weights}"
    return 0
  fi
  echo "[eval] ${label}: ${weights}"
  if [[ "$USE_SIF" == "1" ]]; then
    "$CONTAINER_CMD" exec --nv -B "$BIND_PATHS" "$SIF" \
      python val_dual.py \
        --data "data/c2b_${EXP_NAME}_val.yaml" \
        --weights "$weights" \
        --img "$IMG_SIZE" \
        --batch "$VAL_BATCH" \
        --device "$DEVICE" \
        --project "$OUT_BASE" \
        --name "$label" \
        --exist-ok 2>&1 | tee "$OUT_BASE/${label}_stdout.txt"
  else
    python val_dual.py \
      --data "data/c2b_${EXP_NAME}_val.yaml" \
      --weights "$weights" \
      --img "$IMG_SIZE" \
      --batch "$VAL_BATCH" \
      --device "$DEVICE" \
      --project "$OUT_BASE" \
      --name "$label" \
      --exist-ok 2>&1 | tee "$OUT_BASE/${label}_stdout.txt"
  fi
}

echo "[skip] r0_pretrain: raw yolov9-c.pt is COCO 80-class and cannot be evaluated with 8-class BDD yaml"
run_eval "r1_global_round_1" "${RUN_ROOT}/${EXP_NAME}/global_round_weights/global_round_1.pt"
run_eval "r2_global_round_2" "${RUN_ROOT}/${EXP_NAME}/global_round_weights/global_round_2.pt"
run_eval "r3_global_round_3" "${RUN_ROOT}/${EXP_NAME}/global_round_weights/global_round_3.pt"

python3 - <<'PY'
from pathlib import Path
import csv, re
base=Path('fed_c2b_runs/nano4_h200_50e_b192_8gpu/size/bdd_eval_round_sweep')
classes=['person','car','truck','rider','motorcycle','bicycle','bus','train']
rows=[]
for txt in sorted(base.glob('*_stdout.txt')):
    label=txt.name.replace('_stdout.txt','')
    lines=txt.read_text(errors='ignore').splitlines()
    parsed=[]
    for line in lines:
        parts=line.strip().split()
        if len(parts)>=7 and (parts[0]=='all' or parts[0].isdigit()):
            cls=parts[0]
            if cls.isdigit():
                cls=classes[int(cls)] if int(cls)<len(classes) else cls
            parsed.append([label, cls, parts[1], parts[2], parts[3], parts[4], parts[5], parts[6]])
    # Keep last eval table if repeated
    if parsed:
        all_pos=[i for i,r in enumerate(parsed) if r[1]=='all']
        if all_pos:
            parsed=parsed[all_pos[-1]:all_pos[-1]+9]
        rows.extend(parsed)
with (base/'metrics_summary_all_rounds.csv').open('w', newline='') as f:
    w=csv.writer(f)
    w.writerow(['checkpoint','class','images','instances','precision','recall','mAP50','mAP50_95'])
    w.writerows(rows)
print(base/'metrics_summary_all_rounds.csv')
for r in rows:
    if r[1]=='all':
        print(','.join(r))
PY

echo "Done. Results in ${OUT_BASE}"
