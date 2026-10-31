#!/usr/bin/env bash
#SBATCH --job-name=fgovd_sc_e3iid
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=12
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -Eeuo pipefail
source ${CONDA_ROOT}/etc/profile.d/conda.sh
conda activate yoloe
export PYTHONPATH="${WORK_ROOT}/ovod_python_deps/py310_pycocotools_2.0.11:${YOLOE_REPO}/third_party/lvis-api:${YOLOE_FRAMEWORK_ROOT}/stanford_car/scripts:${YOLOE_REPO}:${PYTHONPATH:-}"
export TMPDIR="/tmp/stanford_car_e3iid_${SLURM_JOB_ID}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "${TMPDIR}"
python -c 'import pycocotools, lvis; print("EVALUATION_DEPENDENCIES=PASS")'
python ${YOLOE_FRAMEWORK_ROOT}/stanford_car/scripts/prepare_client_cache_views.py \
  --data-root ${DATA_ROOT}/stanford_car_model189 --clients 4
python ${YOLOE_FRAMEWORK_ROOT}/stanford_car/scripts/run_fl_model189_iid.py \
  --repo-root ${YOLOE_REPO} \
  --data-root ${DATA_ROOT}/stanford_car_model189 \
  --checkpoint ${YOLOE_REPO}/yoloe-v8l-seg-det.pt \
  --baseline ${YOLOE_FRAMEWORK_ROOT}/stanford_car/results/central/central_summary.json \
  --out-root ${YOLOE_FRAMEWORK_ROOT}/stanford_car/results/fl_iid \
  --rounds 20 --local-epochs 1 --batch 64 --workers 6 --resume \
  --wandb-project fgovd_stanford_fl_iid \
  --wandb-run-id stanford_model189_fl_iid
