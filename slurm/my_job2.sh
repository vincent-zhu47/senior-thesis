#!/bin/bash

#SBATCH -A prio_ql324
#SBATCH --job-name=task
#SBATCH --output=task_tune_%j.txt
#SBATCH --ntasks=1
#SBATCH --mem=16GB
#SBATCH --cpus-per-task=8
#SBATCH --gpus=b200:3
#SBATCH --partition=priority_gpu
#SBATCH --time=24:00:00
#SBATCH --mail-type=ALL

module reset
module load miniconda CUDA/12.8.0
conda activate finetune

pip install flash-attn --no-build-isolation

python3 ft_scripts/finetuning_v2.py
# python3 ft_scripts/unsloth_tune.py
