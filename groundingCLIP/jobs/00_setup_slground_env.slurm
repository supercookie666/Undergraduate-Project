#!/usr/bin/env bash
#SBATCH --job-name=slg_setup
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -Eeuo pipefail

module purge
module load cuda/12.6 gcc/12.2

REPO=${GROUNDINGCLIP_REPO}
RUNTIME=${SLGROUND_RUNTIME}
ENV_PREFIX=${RUNTIME}/env
BUILD_ROOT=/tmp/slground_setup_${SLURM_JOB_ID}

source ${CONDA_ROOT}/etc/profile.d/conda.sh
mkdir -p "${RUNTIME}/checkpoints" "${RUNTIME}/work_dirs" \
    "${REPO}/logs" "${BUILD_ROOT}"

export TMPDIR="${BUILD_ROOT}"
export PIP_CACHE_DIR="${BUILD_ROOT}/pip-cache"
export TORCH_EXTENSIONS_DIR="${BUILD_ROOT}/torch-extensions"
export PYTHONNOUSERSITE=1
export CUDA_HOME=$(dirname "$(dirname "$(command -v nvcc)")")
export FORCE_CUDA=1
export TORCH_CUDA_ARCH_LIST="9.0"
export MAX_JOBS=8

if [[ ! -x "${ENV_PREFIX}/bin/python" ]]; then
    conda create --prefix "${ENV_PREFIX}" python=3.10 -y
fi
conda activate "${ENV_PREFIX}"

python -m pip install --no-cache-dir \
    torch==2.4.1 torchvision==0.19.1 \
    --index-url https://download.pytorch.org/whl/cu124
python -m pip install --no-cache-dir \
    "setuptools==69.5.1" "numpy==1.24.4" "mmengine==0.10.5" ninja

git clone --depth 1 --branch v2.1.0 \
    https://github.com/open-mmlab/mmcv.git "${BUILD_ROOT}/mmcv"
MMCV_WITH_OPS=1 FORCE_CUDA=1 python -m pip install \
    --no-cache-dir --no-build-isolation "${BUILD_ROOT}/mmcv"

python -m pip install --no-cache-dir \
    "transformers==4.40.0" "nltk==3.9.1" "fairscale==0.4.13" ftfy regex \
    "opencv-python==4.8.1.78" "pycocotools==2.0.7" \
    "terminaltables==3.1.10" "scipy==1.10.1" "shapely==2.0.6" \
    "tensorboard==2.11.0" "lvis==0.5.3" wandb
python -m pip install --no-cache-dir --no-build-isolation --no-deps \
    -e "${REPO}"
python -m pip install --no-cache-dir "setuptools==60.2.0" "openmim==0.3.9"

mkdir -p "${RUNTIME}/nltk_data"
export NLTK_DATA="${RUNTIME}/nltk_data"
python -c "import nltk; p='${RUNTIME}/nltk_data'; [nltk.download(x, download_dir=p, quiet=True, raise_on_error=True) for x in ('punkt', 'punkt_tab', 'averaged_perceptron_tagger', 'averaged_perceptron_tagger_eng')]"

TORCH_LIB=$(python -c "import os, torch; print(os.path.join(os.path.dirname(torch.__file__), 'lib'))")
CUDNN_LIB=$(python -c "import os, nvidia.cudnn; print(os.path.join(os.path.dirname(nvidia.cudnn.__file__), 'lib'))")
NVJIT_LIB=$(python -c "import os, nvidia.nvjitlink; print(os.path.join(os.path.dirname(nvidia.nvjitlink.__file__), 'lib'))")
export LD_LIBRARY_PATH="${TORCH_LIB}:${CUDNN_LIB}:${NVJIT_LIB}:${LD_LIBRARY_PATH:-}"

python -c "import torch, mmcv, mmengine, mmdet; from mmcv.ops import nms, MultiScaleDeformableAttention; print('torch', torch.__version__, 'cuda', torch.version.cuda); print('mmcv', mmcv.__version__, 'mmengine', mmengine.__version__, 'mmdet', mmdet.__version__); print('cuda_available', torch.cuda.is_available(), 'gpu', torch.cuda.get_device_name(0)); print('mmcv_ops_ok', nms.__name__, MultiScaleDeformableAttention.__name__)"
python -m pip check

rm -rf "${BUILD_ROOT}"
echo "SLGROUND_ENV_READY=${ENV_PREFIX}"
