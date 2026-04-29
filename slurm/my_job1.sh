#!/bin/bash

#SBATCH --job-name=finetune1
#SBATCH --output=gpu_job1.txt
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=rtx_pro_6000_blackwell:2
#SBATCH --partition=gpu_rtx6000
#SBATCH --time=1:00:00
#SBATCH --mail-type=ALL

# python3 -m venv .venv
source .venv/bin/activate
# pip3 install -U torch transformers peft trl bitsandbytes datasets networkx accelerate
python3 finetuning_accelerated.py