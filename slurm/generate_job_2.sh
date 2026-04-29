#!/bin/bash

#SBATCH --job-name=generate_Graphs_2
#SBATCH --output=graphs_job_2.txt
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=3
#SBATCH --partition=gpu
#SBATCH --time=14:00:00
#SBATCH --mail-type=ALL

# python3 -m venv .venv
source .venv/bin/activate
# pip3 uninstall -y torch torchvision torchaudio triton nvidia-cuda-runtime nvidia-cublas nvidia-cufft nvidia-cufile nvidia-curand nvidia-cusolver nvidia-cusparse nvidia-nccl nvidia-nvtx cuda-bindings
# pip3 install -U torch transformers peft trl bitsandbytes datasets networkx accelerate kernels nvidia-nccl-cu12
python3 generate_graph.py