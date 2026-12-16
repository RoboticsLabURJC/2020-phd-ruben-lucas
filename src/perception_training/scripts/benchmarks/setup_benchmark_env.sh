#!/bin/bash

# Exit on error
set -e

PROJECT_ROOT="$( cd "$( dirname "${BASH_SOURCE[0]}" )/.." &> /dev/null && pwd )"
cd "$PROJECT_ROOT"

echo ">>> Detecting CUDA version..."
if command -v nvcc > /dev/null; then
    NVCC_VERSION=$(nvcc --version | grep "release" | awk '{print $6}' | cut -c2- | cut -d'.' -f1-2)
    echo ">>> System CUDA version: $NVCC_VERSION"
    
    NVCC_PATH=$(which nvcc)
    export CUDA_HOME=$(dirname $(dirname $NVCC_PATH))
    export PATH=$CUDA_HOME/bin:$PATH
    export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
    echo ">>> Set CUDA_HOME to: $CUDA_HOME"
else
    echo ">>> ERROR: nvcc not found. Please install CUDA drivers before proceeding."
    exit 1
fi

echo ">>> Creating virtual environment 'venv_benchmark'..."
rm -rf venv_benchmark
python3 -m venv venv_benchmark

echo ">>> Activating virtual environment..."
source venv_benchmark/bin/activate

echo ">>> Upgrading pip, setuptools, and wheel..."
pip install --upgrade pip setuptools wheel

# Determine Torch version based on CUDA version
if [[ "$NVCC_VERSION" == "12."* ]]; then
    echo ">>> Detected CUDA 12.x. Installing Torch 2.1.0+cu121..."
    pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu121
    MMCV_LINK="https://download.openmmlab.com/mmcv/dist/cu121/torch2.1.0/index.html"
    MMCV_PKG="mmcv>=2.1.0"
elif [[ "$NVCC_VERSION" == "11."* ]]; then
    echo ">>> Detected CUDA 11.x. Installing Torch 1.10.1+cu111..."
    pip install torch==1.10.1+cu111 torchvision==0.11.2+cu111 -f https://download.pytorch.org/whl/cu111/torch_stable.html
    MMCV_LINK="https://download.openmmlab.com/mmcv/dist/cu111/torch1.10.0/index.html"
    MMCV_PKG="mmcv-full==1.4.0"
else
    echo ">>> Unknown CUDA version $NVCC_VERSION. Attempting default install..."
    pip install torch torchvision
    MMCV_PKG="mmcv"
    MMCV_LINK=""
fi

echo ">>> Installing dependencies from requirements_benchmark.txt..."
pip install -r requirements_benchmark.txt

if [ -n "$MMCV_LINK" ]; then
    pip install $MMCV_PKG -f $MMCV_LINK
else
    pip install $MMCV_PKG
fi

echo ">>> Compiling NMS for LaneATT (PersFormer)..."
if [ -d "PersFormer_3DLane/models/nms" ]; then
    cd PersFormer_3DLane/models/nms
    rm -rf build dist src/*.egg-info
    # Use python3 explicitly and avoid any alias
    /usr/bin/env python3 setup.py install
    cd "$PROJECT_ROOT"
else
    echo ">>> ERROR: PersFormer NMS directory not found!"
    exit 1
fi

echo ">>> Patching venv activate script for LD_LIBRARY_PATH..."
VENV_ACTIVATE="venv_benchmark/bin/activate"
echo "" >> "$VENV_ACTIVATE"
echo "# Patch for PersFormer NMS dependencies" >> "$VENV_ACTIVATE"
echo 'export TORCH_LIB_PATH=$(python3 -c "import torch; import os; print(os.path.dirname(torch.__file__) + \"/lib\")")' >> "$VENV_ACTIVATE"
echo 'export LD_LIBRARY_PATH=$TORCH_LIB_PATH:$LD_LIBRARY_PATH' >> "$VENV_ACTIVATE"

echo "=========================================================================="
echo " SETUP COMPLETE!"
echo " CUDA: $NVCC_VERSION | Torch: $(python3 -c 'import torch; print(torch.__version__)')"
echo "=========================================================================="
