#!/bin/bash

# --- 設定變數 ---
CONDA_INSTALL_PATH="$HOME/miniconda3"
ENV_NAME="openmmlab-user"

# 錯誤處理
set -e

echo "=== 開始安裝流程 ==="

# 0. 安裝基本工具 (需要 root 或 sudo)
echo "[0/6] 安裝基本工具..."
if command -v apt-get &> /dev/null; then
    if [ "$EUID" -eq 0 ]; then
        apt-get update && apt-get upgrade -y && apt-get install -y \
            wget git vim \
            libgl1 libglib2.0-0 libsm6 libxext6 libxrender-dev
    else
        echo "警告：沒有 root 權限，嘗試用 sudo..."
        sudo apt-get update && sudo apt-get upgrade -y && sudo apt-get install -y \
            wget git vim \
            libgl1 libglib2.0-0 libsm6 libxext6 libxrender-dev
    fi
else
    echo "警告：apt-get 不存在，假設依賴已安裝"
fi

# 1. 檢查並安裝 Miniconda (若無)
if [ ! -d "$CONDA_INSTALL_PATH" ]; then
    echo "[1/6] 正在下載並安裝 Miniconda..."
    wget --quiet https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O ~/miniconda.sh
    bash ~/miniconda.sh -b -p "$CONDA_INSTALL_PATH"
    rm ~/miniconda.sh
    echo "Miniconda 安裝完成。"
else
    echo "[1/6] Miniconda 已存在，跳過。"
fi

# 載入 Conda
source "$CONDA_INSTALL_PATH/etc/profile.d/conda.sh"

# 接受 Conda Terms of Service
echo "[1.5/6] 接受 Conda Terms of Service..."
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main || true
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r || true

# 2. 建立環境 (乾淨的 Python 3.8，不含 GCC)
if conda info --envs | grep -q "$ENV_NAME"; then
    echo "[2/6] 環境 $ENV_NAME 已存在。"
else
    echo "[2/6] 建立 Conda 環境..."
    conda create -n "$ENV_NAME" python=3.8 -y
fi

# 啟動環境
conda activate "$ENV_NAME"

# 3. 設定環境變數 (使用系統 CUDA)
echo "[3/6] 設定 CUDA 環境變數..."
export CUDA_HOME=/usr/local/cuda
export PATH=$CUDA_HOME/bin:$CONDA_PREFIX/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
export FORCE_CUDA=1
export TORCH_CUDA_ARCH_LIST="7.0 7.5 8.0 8.6 8.9 9.0+PTX"

# 驗證 NVCC
if ! command -v nvcc &> /dev/null; then
    echo "錯誤: 找不到 nvcc，請確認 CUDA 已安裝在 /usr/local/cuda"
    exit 1
fi
echo "NVCC 版本: $(nvcc --version | grep release)"
echo "GCC 版本: $(gcc --version | head -1)"

# 4. 安裝 PyTorch
echo "[4/6] 安裝 PyTorch 2.4.1..."
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124

# 5. 編譯 MMCV
echo "[5/6] 編譯 MMCV 2.1.0 (這會花一點時間)..."
pip install openmim ninja
mim install "mmengine>=0.10.0"

if [ -d "/tmp/mmcv_user" ]; then rm -rf /tmp/mmcv_user; fi
git clone -b v2.1.0 https://github.com/open-mmlab/mmcv.git /tmp/mmcv_user
cd /tmp/mmcv_user
MMCV_WITH_OPS=1 pip install -e .
cd - 

# 6. 安裝專案其餘依賴
echo "[6/6] 安裝專案依賴 (Transformers, NLTK)..."
pip install --no-cache-dir charset-normalizer transformers nltk fairscale

# 下載 NLTK 數據
python -c "import nltk; nltk.download('punkt'); nltk.download('averaged_perceptron_tagger')"

# 安裝當前專案
if [ -f "setup.py" ]; then
    pip install -e .
fi

echo "=== 安裝完成 ==="
echo "請使用以下指令啟動："
echo "source $CONDA_INSTALL_PATH/etc/profile.d/conda.sh"
echo "conda activate $ENV_NAME"
echo "export CUDA_HOME=/usr/local/cuda"
