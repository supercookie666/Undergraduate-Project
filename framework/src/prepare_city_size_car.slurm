#!/usr/bin/env bash
#SBATCH --job-name=prep_city_size
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -Eeuo pipefail

WROOT="${YOLOE_FRAMEWORK_ROOT}"
source "${WROOT}/conf/city_size_car_fedhla_ddpt.env"

export TMPDIR="${WORK_ROOT}/tmp/prep_city_size_${SLURM_JOB_ID}"
mkdir -p "${WROOT}/logs" "${TMPDIR}"

source ${CONDA_ROOT}/etc/profile.d/conda.sh
conda activate yoloe

python "${WROOT}/src/prepare_city_size_car.py" \
    --city-voc ${WORK_ROOT}/Cityscapes_dataset/Cityscapes_dataset/VOC2007 \
    --bdd-yolo ${WORK_ROOT}/bdd100k_yolov9 \
    --output "${DATA_ROOT}" \
    --seed "${DATA_SEED}" \
    --val-ratio "${CITY_VAL_RATIO}"

echo "PREP_CITY_SIZE_CAR_OK"
