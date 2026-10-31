#!/bin/bash
# =============================================================================
# MMDetection Setup Script - PyTorch 2.10.0 + CUDA 12.6 (H200 Support)
# Base Image: nvcr.io/nvidia/cuda:12.6.3-devel-ubuntu22.04
# 特點: PyTorch 2.10.0 + 從源碼編譯 mmcv (支援 H200/sm_90)
# =============================================================================

set -e

echo "=== MMDetection 環境安裝 (PyTorch 2.10.0 + CUDA 12.6) ==="
echo "Target: PyTorch 2.10.0 + torchvision 0.25.0 + mmcv (Source)"
echo "Architecture: 7.0 7.5 8.0 8.6 8.9 9.0+PTX (包含 H200)"

# -----------------------------------------------------------------------------
# 1. 安裝系統依賴
# -----------------------------------------------------------------------------
echo "[1/7] 安裝系統依賴..."
apt-get update && apt-get install -y --no-install-recommends \
    wget curl git vim ninja-build \
    libgl1 libglib2.0-0 libsm6 libxext6 libxrender-dev \
    && rm -rf /var/lib/apt/lists/*

# -----------------------------------------------------------------------------
# 2. 安裝 Miniconda
# -----------------------------------------------------------------------------
echo "[2/7] 安裝 Miniconda..."
if [ ! -d "/opt/conda" ]; then
    wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/miniconda.sh
    bash /tmp/miniconda.sh -b -p /opt/conda
    rm /tmp/miniconda.sh
fi

export PATH="/opt/conda/bin:$PATH"
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r
source /opt/conda/etc/profile.d/conda.sh


# 創建環境
conda create -n mmdet python=3.10 -y
conda activate mmdet

# 固定 numpy 1.x
conda install numpy=1.24 -y

# -----------------------------------------------------------------------------
# 3. 設定 CUDA 環境變數 (H200 支援)
# -----------------------------------------------------------------------------
echo "[3/7] 設定 CUDA 環境變數..."
export CUDA_HOME=/usr/local/cuda
export PATH=$CUDA_HOME/bin:$CONDA_PREFIX/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
export FORCE_CUDA=1
# 重點：包含 9.0 (H200 Hopper) 
export TORCH_CUDA_ARCH_LIST="7.0 7.5 8.0 8.6 8.9 9.0+PTX"

# 驗證 NVCC
if ! command -v nvcc &> /dev/null; then
    echo "錯誤: 找不到 nvcc，請確認 CUDA 已安裝在 /usr/local/cuda"
    exit 1
fi
echo "NVCC 版本: $(nvcc --version | grep release)"
echo "GCC 版本: $(gcc --version | head -1)"

# -----------------------------------------------------------------------------
# 4. 安裝 PyTorch 2.10.0 + CUDA 12.6
# -----------------------------------------------------------------------------
echo "[4/7] 安裝 PyTorch 2.10.0..."
pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu126

# 確保 numpy 還是 1.x
conda install numpy=1.24 -y

# -----------------------------------------------------------------------------
# 5. 從源碼編譯 MMCV (支援 H200)
# -----------------------------------------------------------------------------
echo "[5/7] 編譯 MMCV (這會花 10-20 分鐘)..."

# 直接用 pip 安裝 mmengine (避免 mim 的 torch import 問題)
pip install "mmengine>=0.10.0" ninja

# 確保 numpy
conda install numpy=1.24 -y

# 設定 LD_LIBRARY_PATH 讓 PyTorch 用自己的 CUDA 庫 (包含 nvjitlink)
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib/python3.10/site-packages/torch/lib:$CONDA_PREFIX/lib/python3.10/site-packages/nvidia/nvjitlink/lib:$LD_LIBRARY_PATH

# 驗證 torch 可以 import
python -c "import torch; print(f'PyTorch {torch.__version__} loaded successfully')"

# Clone 並編譯 MMCV 最新版
# 注意：mmcv 2.1.0 可能需更新以支援 PyTorch 2.10.0，嘗試用 main branch
if [ -d "/tmp/mmcv_user" ]; then rm -rf /tmp/mmcv_user; fi
git clone --depth 1 https://github.com/open-mmlab/mmcv.git /tmp/mmcv_user
cd /tmp/mmcv_user
MMCV_WITH_OPS=1 FORCE_CUDA=1 pip install -e . --no-build-isolation -v
cd ~/mmdetection

# -----------------------------------------------------------------------------
# 6. 安裝專案依賴
# -----------------------------------------------------------------------------
echo "[6/7] 安裝專案依賴..."

# 強制 numpy 1.24
pip install "numpy==1.24.4" --force-reinstall

# opencv (相容 numpy 1.x)
pip install "opencv-python==4.8.1.78" --no-deps
pip install "numpy==1.24.4" --force-reinstall

# mmdet 依賴
pip install pycocotools terminaltables shapely "scipy>=1.10,<2.0"
pip install "numpy==1.24.4" --force-reinstall

# transformers (固定版本)
pip install "transformers==4.40.0"
pip install "numpy==1.24.4" --force-reinstall

# 其他依賴 (--no-deps 避免 lvis 升級 numpy)
pip install nltk ftfy regex
pip install lvis --no-deps
pip install "numpy==1.24.4" --force-reinstall

# 下載 NLTK 數據
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('averaged_perceptron_tagger'); nltk.download('averaged_perceptron_tagger_eng')"

# -----------------------------------------------------------------------------
# 7. 安裝 mmdetection
# -----------------------------------------------------------------------------
echo "[7/7] 安裝 mmdetection..."
cd ~/mmdetection
pip install -e . --no-deps --no-build-isolation

# -----------------------------------------------------------------------------
# 驗證安裝
# -----------------------------------------------------------------------------
echo ""
echo "=== 驗證安裝 ==="
python -c "
import numpy as np
print(f'NumPy: {np.__version__}')

import cv2
print(f'OpenCV: {cv2.__version__}')

import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
print(f'Arch List: {torch.cuda.get_arch_list()}')

import mmcv
print(f'MMCV: {mmcv.__version__}')

from mmcv.ops import nms
print('MMCV ops: OK (Compiled with H200 support)')

import mmdet
print(f'MMDetection: {mmdet.__version__}')

import pycocotools
print('pycocotools: OK')
"

echo ""
echo "=== 安裝完成 ==="
echo ""
echo "注意事項:"
echo "  1. 已使用 CUDA 12.6.3 的基礎鏡像 nvcr.io/nvidia/cuda:12.6.3-devel-ubuntu22.04"
echo "  2. PyTorch 2.10.0 是最新版本，部分套件可能尚未完全支援"
echo ""
echo "使用方式:"
echo "  docker run --gpus all -it --rm --shm-size=16g \\"
echo "    -v \$(pwd):/workspace -w /workspace \\"
echo "    nvcr.io/nvidia/cuda:12.6.3-devel-ubuntu22.04 bash setup_pytorch210.sh"
echo ""
echo "進入環境後執行:"
echo "  source /opt/conda/etc/profile.d/conda.sh && conda activate mmdet"
