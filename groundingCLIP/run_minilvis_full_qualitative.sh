#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-cache}"
export WANDB_MODE=disabled

ROOT="work_dirs/minilvis_qualitative_groundingclip_vs_groundingdino/full_4809"
ANN="data/coco/annotations/lvis_v1_minival_inserted_image_name.json"

mkdir -p "${ROOT}/predictions"

"${PYTHON_BIN}" tools/test.py \
  configs/mm_grounding_dino/lvis/grounding_dino_swin-t_obj365_align_freezeclip4xh200_cocoval_zeroshot_minilvis_pilot.py \
  work_dirs/grounding_dino_swin-t_pretrain_obj365_8xb2_30e_align_obj365freezeclip4xh200_cocoval_fairbs16/epoch_30.pth \
  --work-dir "${ROOT}/inference_dino" \
  --out "${ROOT}/predictions/grounding_dino.pkl" \
  --cfg-options \
  test_dataloader.dataset.ann_file="${ANN}" \
  test_evaluator.ann_file="${ANN}"

"${PYTHON_BIN}" tools/test.py \
  configs/groundingCLIP/lvis/swin-t_clip-large_obj365freezeclip4xh200_cocoval_no_text_sa_zeroshot_minilvis_pilot.py \
  work_dirs/swin-t_clip-large_scratch_30e_obj365FreezeCLIP4xH200COCOVal_no_text_self_attention/epoch_26.pth \
  --work-dir "${ROOT}/inference_clip" \
  --out "${ROOT}/predictions/grounding_clip.pkl" \
  --cfg-options \
  test_dataloader.dataset.ann_file="${ANN}" \
  test_evaluator.ann_file="${ANN}"

"${PYTHON_BIN}" \
  experiments/scripts/select_minilvis_groundingclip_qualitative.py \
  --ann-file "${ANN}" \
  --dino-predictions "${ROOT}/predictions/grounding_dino.pkl" \
  --clip-predictions "${ROOT}/predictions/grounding_clip.pkl" \
  --output-dir "${ROOT}" \
  --top-k 100

echo "Results written to ${ROOT}"
