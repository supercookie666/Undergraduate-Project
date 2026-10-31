#!/usr/bin/env bash
#SBATCH --job-name=fgovd_fl_bame_m3
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=12
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -Eeuo pipefail
source ${CONDA_ROOT}/etc/profile.d/conda.sh
conda activate yoloe

ROOT=${YOLOE_FRAMEWORK_ROOT}/stanford_car
REPO=${YOLOE_REPO}
DATA=${DATA_ROOT}/stanford_car_model189
BASE=${YOLOE_REPO}/yoloe-v8l-seg-det.pt
SPECIALIST=${ROOT}/results/fl_baseline100/iid_r005_e20/model189_fl_iid_best.pt
BASELINE=${ROOT}/results/central/central_summary.json
OUT=${ROOT}/results/fl_bame_m3_single_checkpoint
SCRATCH=/tmp/fl_bame_m3_${SLURM_JOB_ID}

export PYTHONPATH="${WORK_ROOT}/ovod_python_deps/py310_pycocotools_2.0.11:${YOLOE_REPO}/third_party/lvis-api:${ROOT}/scripts:${REPO}:${PYTHONPATH:-}"
export TMPDIR=${SCRATCH}
export WANDB_DIR=${SCRATCH}/wandb
export WANDB_CACHE_DIR=${SCRATCH}/wandb_cache
export WANDB_CONFIG_DIR=${SCRATCH}/wandb_config
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "${SCRATCH}" "${WANDB_DIR}" "${WANDB_CACHE_DIR}" "${WANDB_CONFIG_DIR}" "${OUT}" "${ROOT}/logs"

cleanup() {
  rm -rf -- "${SCRATCH}"
}
trap cleanup EXIT

test -s "${BASE}"
test -s "${SPECIALIST}"
test -s "${BASELINE}"
test -s "${DATA}/config/model189_central.yaml"
test -s "${REPO}/mobileclip_blt.pt"
cd "${REPO}"

PIDS=()
for CLIENT in 0 1 2 3; do
  test -s "${DATA}/manifests/client_${CLIENT}_train.txt"
  mkdir -p "${SCRATCH}/ultralytics_client_${CLIENT}"
  srun --exclusive --exact --nodes=1 --ntasks=1 --gres=gpu:1 --cpus-per-task=12 --mem=64G \
    env YOLO_CONFIG_DIR="${SCRATCH}/ultralytics_client_${CLIENT}" \
    python "${ROOT}/scripts/fl_bame_single_model.py" client \
      --repo-root "${REPO}" \
      --base-checkpoint "${BASE}" \
      --manifest "${DATA}/manifests/client_${CLIENT}_train.txt" \
      --target-yaml "${DATA}/config/model189_central.yaml" \
      --client-id "${CLIENT}" --device 0 \
      --imgsz 640 --batch 4 --max-images 256 --max-vectors 512 \
      --output "${SCRATCH}/client_${CLIENT}.pt" &
  PIDS+=("$!")
done
for PID in "${PIDS[@]}"; do
  wait "${PID}"
done

python "${ROOT}/scripts/fl_bame_single_model.py" server \
  --repo-root "${REPO}" \
  --base-checkpoint "${BASE}" \
  --specialist-checkpoint "${SPECIALIST}" \
  --baseline "${BASELINE}" \
  --specialist-cars-ap50 75.669 \
  --client-stats "${SCRATCH}/client_0.pt" "${SCRATCH}/client_1.pt" "${SCRATCH}/client_2.pt" "${SCRATCH}/client_3.pt" \
  --data-root "${DATA}" \
  --coco-ann ${DATA_ROOT}/coco/annotations/instances_val2017.json \
  --coco-images ${DATA_ROOT}/coco/val2017 \
  --lvis-ann ${DATA_ROOT}/minilvis/annotations/lvis_v1_minival_inserted_image_name.json \
  --lvis-images ${DATA_ROOT}/minilvis/val2017 \
  --eval-script "${ROOT}/scripts/evaluate_open_vocab.py" \
  --output-root "${OUT}" --scratch "${SCRATCH}" \
  --rank 96 --ridge-ratios 0.03 0.1 0.3 1.0 3.0 \
  --wandb-project fgovd_stanford_fl_bame_single_checkpoint \
  --wandb-run-id fl_bame_m3_single_checkpoint_v1 \
  --wandb-run-name FL_BAME_M3_Single_YOLOE

echo "FL_BAME_M3_COMPLETE ${OUT}"
