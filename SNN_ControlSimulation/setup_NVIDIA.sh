#!/bin/bash
# SNN Satellite Controller environment setup for NVIDIA CUDA systems.
# Usage: source setup_NVIDIA.sh

echo "SNN Satellite Controller - NVIDIA CUDA Setup"

# 1. Create the virtual environment if it does not exist
if [ ! -d ".venv_nvidia" ]; then
    echo "[1/3] Creating virtual environment (.venv_nvidia)..."

    if command -v apt &> /dev/null; then
        echo "Linux (apt) detected. Installing python3-venv..."
        sudo apt update && sudo apt install python3-venv python3.10-venv -y
    fi

    python3 -m venv .venv_nvidia || python -m venv .venv_nvidia || py -m venv .venv_nvidia
else
    echo "[1/3] Virtual environment .venv_nvidia already exists."
fi

# 2. Activate the virtual environment (Linux / Git Bash on Windows)
echo "[2/3] Activating virtual environment..."
source .venv_nvidia/bin/activate 2>/dev/null || source .venv_nvidia/Scripts/activate

# 3. Install dependencies with CUDA 12.4 PyTorch wheels
echo "[3/3] Installing dependencies (PyTorch CUDA)..."
python3 -m pip install --upgrade pip
python3 -m pip install numpy h5py scipy matplotlib tqdm snntorch
python3 -m pip install --no-cache-dir torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

echo ""
echo "NVIDIA environment ready. Start training with:"
echo "  python SNN/Derivative/supervised_train_NVIDIA.py"
echo ""
