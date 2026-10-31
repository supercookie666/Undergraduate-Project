#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash run_size_skew_all.sh ${WORK_ROOT}

BASE_WORK="${1:-${WORK_ROOT}}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
ANALYZER="${SCRIPT_DIR}/analyze_size_skew_voc.py"
OUT_BASE="${BASE_WORK}/size_skew_outputs"

mkdir -p "${OUT_BASE}"

echo "[INFO] BASE_WORK=${BASE_WORK}"
echo "[INFO] ANALYZER=${ANALYZER}"
echo "[INFO] OUT_BASE=${OUT_BASE}"

${PYTHON_BIN} "${ANALYZER}" \
  --dataset-name bdd100k \
  --dataset-root "${BASE_WORK}/bdd100k/bdd100k" \
  --split train \
  --size-mode relative \
  --small-thr 0.01 \
  --medium-thr 0.05 \
  --output-dir "${OUT_BASE}/bdd100k_train"

${PYTHON_BIN} "${ANALYZER}" \
  --dataset-name cityscapes \
  --dataset-root "${BASE_WORK}/Cityscapes_dataset/Cityscapes_dataset/VOC2007" \
  --split trainval \
  --size-mode relative \
  --small-thr 0.01 \
  --medium-thr 0.05 \
  --output-dir "${OUT_BASE}/cityscapes_trainval"

${PYTHON_BIN} "${ANALYZER}" \
  --dataset-name kitti \
  --dataset-root "${BASE_WORK}/KITTI/KITTI" \
  --split train \
  --size-mode relative \
  --small-thr 0.01 \
  --medium-thr 0.05 \
  --output-dir "${OUT_BASE}/kitti_train"

echo
echo "[DONE] All analysis finished."
echo "[DONE] Outputs are under: ${OUT_BASE}"
