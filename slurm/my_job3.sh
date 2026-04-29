#!/bin/bash

#SBATCH --job-name=finetune3
#SBATCH --output=gpu_job3.txt
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=h200:3
#SBATCH --partition=gpu_h200
#SBATCH --time=15:00:00
#SBATCH --mail-type=ALL

python3 -m venv .venv
source .venv/bin/activate
pip3 install -U torch transformers peft trl bitsandbytes datasets networkx accelerate
python3 finetuning.py