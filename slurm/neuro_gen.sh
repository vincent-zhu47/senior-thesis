#!/bin/bash

#SBATCH --job-name=gen_2
#SBATCH --output=gen_2_%j.out
#SBATCH --error=gen_2_%j.err
#SBATCH --ntasks=1
#SBATCH --mem=256G
#SBATCH --cpus-per-task=1
#SBATCH --gpus=b200:1
#SBATCH --partition=gpu_b200
#SBATCH --time=10:00:00
#SBATCH --mail-type=ALL

# python3 -m venv .venv
source /nfs/roberts/project/pi_ql324/vz47/cpsc4900/.venv/bin/activate
# pip3 uninstall -y torch torchvision torchaudio triton nvidia-cuda-runtime nvidia-cublas nvidia-cufft nvidia-cufile nvidia-curand nvidia-cusolver nvidia-cusparse nvidia-nccl nvidia-nvtx cuda-bindings
# pip3 install -U torch transformers peft trl bitsandbytes datasets networkx accelerate kernels nvidia-nccl-cu12
python3 /nfs/roberts/project/pi_ql324/vz47/cpsc4900/gen_scripts/generate_adj_lists_v3.py