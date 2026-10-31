#!/usr/bin/env bash
#SBATCH --job-name=slg_c20_m189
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

module purge
module load cuda/12.6 gcc/12.2

REPO=${GROUNDINGCLIP_REPO}
RUNTIME=${SLGROUND_RUNTIME}
ENV_PREFIX=${RUNTIME}/env
CONFIG=${REPO}/configs/nano4/swin-t_clip-large_no_text_sa_o365e20_stanfordcar_model20e.py
CHECKPOINT=${RUNTIME}/checkpoints/groundingCLIP_NoTextSA_o365v1_epoch_20.pth
OUT=${RUNTIME}/work_dirs/central_notextsa_o365e20_model189_20e
JOB_TMP=/tmp/slground_central20_${SLURM_JOB_ID}

source ${CONDA_ROOT}/etc/profile.d/conda.sh
conda activate "${ENV_PREFIX}"

# Keep the job isolated from packages installed in ~/.local.  The latter caused
# the original setup failure by shadowing packages inside this environment.
export PYTHONNOUSERSITE=1
export NLTK_DATA="${RUNTIME}/nltk_data"

TORCH_LIB=$(python -c "import os, torch; print(os.path.join(os.path.dirname(torch.__file__), 'lib'))")
CUDNN_LIB=$(python -c "import os, nvidia.cudnn; print(os.path.join(os.path.dirname(nvidia.cudnn.__file__), 'lib'))")
NVJIT_LIB=$(python -c "import os, nvidia.nvjitlink; print(os.path.join(os.path.dirname(nvidia.nvjitlink.__file__), 'lib'))")
export LD_LIBRARY_PATH="${TORCH_LIB}:${CUDNN_LIB}:${NVJIT_LIB}:${LD_LIBRARY_PATH:-}"

[[ -s "${CHECKPOINT}" ]] || {
    echo "Missing required checkpoint: ${CHECKPOINT}" >&2
    echo "Upload the classmate's O365 NoTextSA epoch-20 checkpoint first." >&2
    exit 2
}

mkdir -p "${OUT}" "${REPO}/logs" "${JOB_TMP}/wandb"
export TMPDIR="${JOB_TMP}"
export WANDB_DIR="${JOB_TMP}/wandb"
export PYTHONPATH="${REPO}:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "${REPO}"
python tools/train.py "${CONFIG}" --work-dir "${OUT}" --amp

find "${OUT}" -maxdepth 1 -type f -name 'epoch_*.pth' \
    ! -name 'epoch_20.pth' -delete
rm -rf "${JOB_TMP}"
