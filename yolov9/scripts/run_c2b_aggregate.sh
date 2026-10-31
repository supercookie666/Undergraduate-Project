#!/usr/bin/env bash
set -euo pipefail

EXP_NAME="${1:?experiment name: random|size|balanced}"
ROUND="${2:?round index, starts at 0}"

REPO_ROOT="${REPO_ROOT:-${YOLOV9_REPO}}"
cd "$REPO_ROOT"

RUN_ROOT="${RUN_ROOT:-fed_c2b_runs}"
RUN_TAG="${RUN_TAG:-default}"
NEXT_ROUND=$((ROUND + 1))
OUT_DIR="${RUN_ROOT}/${EXP_NAME}/global_round_weights"
mkdir -p "$OUT_DIR"

INPUTS=(
  "${RUN_ROOT}/${EXP_NAME}/client_weights/c2b_${RUN_TAG}_${EXP_NAME}_client0_round${ROUND}/weights/best.pt"
  "${RUN_ROOT}/${EXP_NAME}/client_weights/c2b_${RUN_TAG}_${EXP_NAME}_client1_round${ROUND}/weights/best.pt"
  "${RUN_ROOT}/${EXP_NAME}/client_weights/c2b_${RUN_TAG}_${EXP_NAME}_client2_round${ROUND}/weights/best.pt"
)

echo "[C2B][${RUN_TAG}/${EXP_NAME}] aggregating round ${ROUND} -> ${NEXT_ROUND}"
python fed_aggregate.py \
  -i "${INPUTS[@]}" \
  -o "${OUT_DIR}/global_round_${NEXT_ROUND}.pt" \
  --cfg "${CFG:-models/detect/yolov9-c.yaml}" \
  -d "data/c2b_${EXP_NAME}_client0.yaml" \
     "data/c2b_${EXP_NAME}_client1.yaml" \
     "data/c2b_${EXP_NAME}_client2.yaml"
