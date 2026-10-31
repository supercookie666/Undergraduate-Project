#!/usr/bin/env bash
#SBATCH --job-name=fgovd_interp_r2r5
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -Eeuo pipefail
source ${CONDA_ROOT}/etc/profile.d/conda.sh
conda activate yoloe

ROOT=${YOLOE_FRAMEWORK_ROOT}/stanford_car
REPO=${YOLOE_REPO}
DATA=${DATA_ROOT}/stanford_car_model189
OSP=${ROOT}/results/fl_osp/iid_r005_e20
FULLFT=${ROOT}/results/fl_baseline100/iid_r005_e20
OUT=${ROOT}/results/interpolation_ablation/osp_r2_vs_fullft_r5

export PYTHONPATH="${WORK_ROOT}/ovod_python_deps/py310_pycocotools_2.0.11:${REPO}/third_party/lvis-api:${ROOT}/scripts:${REPO}:${PYTHONPATH:-}"
export TMPDIR="/tmp/stanford_interp_r2r5_${SLURM_JOB_ID}"
export WANDB_DIR="${TMPDIR}/wandb"
export WANDB_CACHE_DIR="${TMPDIR}/wandb_cache"
export WANDB_CONFIG_DIR="${TMPDIR}/wandb_config"
export WANDB_MODE=online
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=12

mkdir -p "${TMPDIR}" "${WANDB_DIR}" "${WANDB_CACHE_DIR}" "${WANDB_CONFIG_DIR}" \
  "${OUT}/osp_r2" "${OUT}/fullft_r5" "${ROOT}/logs"

cleanup() {
  rm -rf -- "${TMPDIR}"
}
trap cleanup EXIT

srun --exclusive --exact --nodes=1 --ntasks=1 --gres=gpu:1 \
  --cpus-per-task=12 --mem=64G \
  python -c 'import pycocotools, lvis, wandb, torch; assert torch.cuda.device_count() == 1; assert torch.cuda.is_available(); torch.zeros(1, device="cuda:0"); print("INTERPOLATION_ABLATION_CUDA=PASS", torch.cuda.get_device_name(0))'

test -s "${REPO}/yoloe-v8l-seg-det.pt"
test -s "${OSP}/fed_osp_best_harmonic.pt"
test -s "${OSP}/fl_metrics.jsonl"
test -s "${FULLFT}/model189_fl_iid_final.pt"
test -s "${FULLFT}/fl_metrics.jsonl"
test -s "${ROOT}/results/central/central_summary.json"

cd "${REPO}"

srun --exclusive --exact --nodes=1 --ntasks=1 --gres=gpu:1 \
  --cpus-per-task=12 --mem=64G \
  python "${ROOT}/scripts/sweep_pretrain_anchor.py" \
  --repo-root "${REPO}" \
  --original "${REPO}/yoloe-v8l-seg-det.pt" \
  --adapted "${OSP}/fed_osp_best_harmonic.pt" \
  --history "${OSP}/fl_metrics.jsonl" \
  --method-label Fed-OSP \
  --reference-round 2 \
  --baseline "${ROOT}/results/central/central_summary.json" \
  --data-root "${DATA}" \
  --out-root "${OUT}/osp_r2" \
  --alphas 0.25 0.50 0.75 0.85 \
  --cars-upper-ap50 0.9025688986 \
  --device 0 --imgsz 640 \
  --wandb-project fgovd_stanford_interpolation_ablation \
  --wandb-run-id stanford_osp_r2_interp_ablation_v3 \
  --wandb-run-name OSP_R2_Pretrain_Interpolation

srun --exclusive --exact --nodes=1 --ntasks=1 --gres=gpu:1 \
  --cpus-per-task=12 --mem=64G \
  python "${ROOT}/scripts/sweep_pretrain_anchor.py" \
  --repo-root "${REPO}" \
  --original "${REPO}/yoloe-v8l-seg-det.pt" \
  --adapted "${FULLFT}/model189_fl_iid_final.pt" \
  --history "${FULLFT}/fl_metrics.jsonl" \
  --method-label Full-FT \
  --reference-round 5 \
  --baseline "${ROOT}/results/central/central_summary.json" \
  --data-root "${DATA}" \
  --out-root "${OUT}/fullft_r5" \
  --alphas 0.25 0.50 0.75 0.85 \
  --cars-upper-ap50 0.9025688986 \
  --device 0 --imgsz 640 \
  --wandb-project fgovd_stanford_interpolation_ablation \
  --wandb-run-id stanford_fullft_r5_interp_ablation_v2 \
  --wandb-run-name FullFT_R5_Pretrain_Interpolation

echo "INTERPOLATION_ABLATION_COMPLETE ${OUT}"
