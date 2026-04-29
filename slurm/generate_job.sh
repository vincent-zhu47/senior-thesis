#!/bin/bash

#SBATCH -A prio_ql324
#SBATCH --job-name=124gen
#SBATCH --output=124gen_%j.txt
#SBATCH --ntasks=1
#SBATCH --mem=16GB
#SBATCH --cpus-per-task=2
#SBATCH --gpus=b200:1
#SBATCH --partition=priority_gpu
#SBATCH --time=4:00:00
#SBATCH --mail-type=ALL

# python3 -m venv .venv
source .venv/bin/activate

# Export Python include path so triton's gcc compilation can find Python.h
# export CPATH=$(python3 -c "import sysconfig; print(sysconfig.get_path('include'))"):$CPATH

# pip3 uninstall -y torch torchvision torchaudio triton nvidia-cuda-runtime nvidia-cublas nvidia-cufft nvidia-cufile nvidia-curand nvidia-cusolver nvidia-cusparse nvidia-nccl nvidia-nvtx cuda-bindings
# pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
# pip3 install torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cu128
# pip3 install -U transformers peft trl bitsandbytes datasets networkx accelerate kernels nvidia-nccl-cu12
# pip3 install -U torch==2.10.0 transformers==5.3.0 peft trl bitsandbytes datasets networkx accelerate
python3 gen_scripts/generate_graph.py