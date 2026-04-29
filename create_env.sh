#!/bin/bash

#SBATCH --job-name=create_env
#SBATCH --output=create_env_%j.out
#SBATCH --error=create_env_%j.err
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00

set -euo pipefail

module load miniconda
module --ignore_cache load CUDA/12.6.0

export CUDA_HOME="$(dirname "$(dirname "$(which nvcc)")")"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"

# Create fresh conda environment
conda create -n qwen35_fla python=3.12 -y
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate qwen35_fla

# Core PyTorch with CUDA 12.4 (compatible with CUDA 12.8 driver)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# Transformers ecosystem
pip install transformers accelerate peft bitsandbytes
pip install huggingface_hub tokenizers safetensors sentencepiece protobuf

# Fast path libraries (need GPU/CUDA at build time)
pip install triton
pip install causal-conv1d
pip install flash-attn --no-build-isolation

# Flash Linear Attention
pip install fla

echo "Environment created successfully!"
python -c "
import torch
print('torch:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
import transformers; print('transformers:', transformers.__version__)
import peft; print('peft:', peft.__version__)
import bitsandbytes; print('bitsandbytes:', bitsandbytes.__version__)
import causal_conv1d; print('causal_conv1d: OK')
import flash_attn; print('flash_attn:', flash_attn.__version__)
import fla; print('fla:', fla.__version__)
print('All packages installed successfully!')
"
