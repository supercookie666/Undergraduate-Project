#!/usr/bin/env bash
#SBATCH --job-name=fgovd_sc_prepare
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --time=0-08:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -Eeuo pipefail
source ${CONDA_ROOT}/etc/profile.d/conda.sh
conda activate yoloe
export TMPDIR="/tmp/stanford_car_prepare_${SLURM_JOB_ID}"
mkdir -p "${TMPDIR}"
python ${YOLOE_FRAMEWORK_ROOT}/stanford_car/scripts/prepare_model189_iid.py \
  --archive ${WORK_ROOT}/Vehicle_dataset.tar \
  --out ${DATA_ROOT}/stanford_car_model189
echo "STANFORD_CAR_MODEL189_PREPARATION_COMPLETE"
