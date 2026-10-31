#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python}"
NUM_IMAGES="${1:-1000}"
case "${NUM_IMAGES}" in
  1000|2000) ;;
  *)
    echo "Usage: $0 {1000|2000}" >&2
    exit 2
    ;;
esac

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-cache}"
export WANDB_MODE=disabled

ROOT="work_dirs/minilvis_qualitative_groundingclip_vs_groundingdino/subset_${NUM_IMAGES}"
FULL_ANN="data/coco/annotations/lvis_v1_minival_inserted_image_name.json"
SUBSET_ANN="${ROOT}/pilot_annotations.json"

mkdir -p "${ROOT}/predictions"

"${PYTHON_BIN}" experiments/scripts/prepare_minilvis_complex_pilot.py \
  --ann-file "${FULL_ANN}" \
  --output-dir "${ROOT}" \
  --top-k "${NUM_IMAGES}"

"${PYTHON_BIN}" tools/test.py \
  configs/mm_grounding_dino/lvis/grounding_dino_swin-t_obj365_align_freezeclip4xh200_cocoval_zeroshot_minilvis_pilot.py \
  work_dirs/grounding_dino_swin-t_pretrain_obj365_8xb2_30e_align_obj365freezeclip4xh200_cocoval_fairbs16/epoch_30.pth \
  --work-dir "${ROOT}/inference_dino" \
  --out "${ROOT}/predictions/grounding_dino.pkl" \
  --cfg-options \
  test_dataloader.dataset.ann_file="${SUBSET_ANN}" \
  test_evaluator.ann_file="${SUBSET_ANN}"

"${PYTHON_BIN}" tools/test.py \
  configs/groundingCLIP/lvis/swin-t_clip-large_obj365freezeclip4xh200_cocoval_no_text_sa_zeroshot_minilvis_pilot.py \
  work_dirs/swin-t_clip-large_scratch_30e_obj365FreezeCLIP4xH200COCOVal_no_text_self_attention/epoch_26.pth \
  --work-dir "${ROOT}/inference_clip" \
  --out "${ROOT}/predictions/grounding_clip.pkl" \
  --cfg-options \
  test_dataloader.dataset.ann_file="${SUBSET_ANN}" \
  test_evaluator.ann_file="${SUBSET_ANN}"

"${PYTHON_BIN}" \
  experiments/scripts/select_minilvis_groundingclip_qualitative.py \
  --ann-file "${SUBSET_ANN}" \
  --dino-predictions "${ROOT}/predictions/grounding_dino.pkl" \
  --clip-predictions "${ROOT}/predictions/grounding_clip.pkl" \
  --output-dir "${ROOT}" \
  --top-k 100

mkdir -p \
  "${ROOT}/comparisons/ranked/grounding_dino" \
  "${ROOT}/comparisons/ranked/grounding_clip"

while IFS=, read -r rank image_id filename rest; do
  prefix=$(printf "%03d" "${rank}")
  basename=${filename##*/}
  cp \
    "${ROOT}/grounding_dino/${basename}" \
    "${ROOT}/comparisons/ranked/grounding_dino/${prefix}_${basename}"
  cp \
    "${ROOT}/grounding_clip/${basename}" \
    "${ROOT}/comparisons/ranked/grounding_clip/${prefix}_${basename}"
done < <(sed -n "2,101p" "${ROOT}/ranking.csv")

echo "Results written to ${ROOT}"
