#!/bin/bash

#SBATCH --job-name=finetune4
#SBATCH --output=gpu_job4.txt
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=h200:4
#SBATCH --partition=gpu_h200
#SBATCH --time=10:00:00
#SBATCH --mail-type=ALL

python3 -m venv .venv
source .venv/bin/activate
pip3 install -U torch transformers peft trl bitsandbytes datasets networkx accelerate
python3 finetuning.py