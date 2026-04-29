#!/bin/bash

#SBATCH -A prio_ql324
#SBATCH --job-name=400fine
#SBATCH --output=400fine_%j.txt
#SBATCH --ntasks=1
#SBATCH --mem=16GB
#SBATCH --cpus-per-task=4
#SBATCH --gpus=b200:4
#SBATCH --partition=priority_gpu
#SBATCH --time=6:00:00
#SBATCH --mail-type=ALL

source .venv/bin/activate
accelerate launch \
    --multi_gpu \
    --num_processes=4 \
    --mixed_precision=bf16 \
    --dynamo_backend=no \
    ft_scripts/400fine.py
