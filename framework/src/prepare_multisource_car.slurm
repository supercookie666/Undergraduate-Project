#!/usr/bin/env bash
#SBATCH --job-name=prep_ms_car
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -Eeuo pipefail

WROOT="${YOLOE_FRAMEWORK_ROOT}"
source "${WROOT}/conf/multisource_car_pe.env"

SIM_ROOT="${SIM10K_ROOT}"
RAW_ROOT="${SIM_ROOT}/raw"

export TMPDIR="${WORK_ROOT}/tmp/prep_ms_car_${SLURM_JOB_ID}"
mkdir -p "${WROOT}/logs" "${TMPDIR}" "${RAW_ROOT}"

extract_archive() {
    local archive="$1"
    local destination="$2"
    if tar -tf "${archive}" >/dev/null 2>&1; then
        tar -xf "${archive}" -C "${destination}"
    elif unzip -t "${archive}" >/dev/null 2>&1; then
        unzip -q "${archive}" -d "${destination}"
    else
        echo "Unsupported archive format: ${archive}" >&2
        file "${archive}" >&2
        exit 1
    fi
}

find_archive_with_dir() {
    local wanted_dir="$1"
    local archive
    while IFS= read -r -d '' archive; do
        if tar -tf "${archive}" 2>/dev/null | grep -E "(^|/)${wanted_dir}/" >/dev/null; then
            printf '%s\n' "${archive}"
            return 0
        fi
        if unzip -Z1 "${archive}" 2>/dev/null | grep -E "(^|/)${wanted_dir}/" >/dev/null; then
            printf '%s\n' "${archive}"
            return 0
        fi
    done < <(find "${SIM_ROOT}" -maxdepth 2 -type f \
        \( -iname '*.tar' -o -iname '*.tar.gz' -o -iname '*.tgz' -o -iname '*.zip' \
           -o -iname '*.archive' -o -name 'ks65hc58r' -o -name 'ww72bb84h' \) \
        -print0)
    return 1
}

ensure_sim_dir() {
    local wanted_dir="$1"
    local archive
    if find "${SIM_ROOT}" -type d -name "${wanted_dir}" -print -quit | grep -q .; then
        echo "Found extracted Sim10K ${wanted_dir} below ${SIM_ROOT}"
        return
    fi
    if ! archive="$(find_archive_with_dir "${wanted_dir}")"; then
        echo "Missing Sim10K ${wanted_dir}." >&2
        echo "Put the extracted dataset or its archive below: ${SIM_ROOT}" >&2
        echo "Expected official files include repro_10k_images.tar.gz and repro_10k_annotations.tar.gz." >&2
        find "${SIM_ROOT}" -maxdepth 2 -type f -printf '  %p\n' >&2 || true
        exit 1
    fi
    echo "Extracting ${archive} into ${RAW_ROOT}"
    extract_archive "${archive}" "${RAW_ROOT}"
    find "${SIM_ROOT}" -type d -name "${wanted_dir}" -print -quit | grep -q . || {
        echo "Archive did not produce ${wanted_dir}: ${archive}" >&2
        exit 1
    }
}

ensure_sim_dir JPEGImages
ensure_sim_dir Annotations

source ${CONDA_ROOT}/etc/profile.d/conda.sh
conda activate yoloe

python "${WROOT}/src/prepare_multisource_car.py" \
    --city-voc ${WORK_ROOT}/Cityscapes_dataset/Cityscapes_dataset/VOC2007 \
    --kitti-voc ${WORK_ROOT}/KITTI/KITTI_5cla \
    --sim-root "${SIM_ROOT}" \
    --bdd-yolo ${WORK_ROOT}/bdd100k_yolov9 \
    --output "${DATA_ROOT}" \
    --seed "${DATA_SEED}" \
    --train-count "${TRAIN_IMAGES_PER_CLIENT}" \
    --val-count "${VAL_IMAGES_PER_CLIENT}"

echo "PREP_MULTISOURCE_CAR_OK"
