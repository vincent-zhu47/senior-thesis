#!/bin/bash

#SBATCH --job-name=yarn
#SBATCH --output=log_yarn.txt
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=15
#SBATCH --mem=256G
#SBATCH --gpus=h200:2
#SBATCH --partition=gpu_h200
#SBATCH --time=1:00:00
#SBATCH --mail-type=ALL

# python3 -m venv .venv
source .venv/bin/activate

module load CUDA/12.6.0
export TRITON_CACHE_DIR=/tmp/triton_cache_${SLURM_JOB_ID}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# pip3 install -U torch transformers peft trl bitsandbytes datasets networkx accelerate
# accelerate launch --use_deepspeed \
#     --deepspeed_config_file ds_zero3_config.json \
#     --num_processes 2 \
# #     finetuning_yarn_128k.py
# deepspeed --num_gpus 2 finetuning_yarn_128k.py \
#     --deepspeed ds_zero3_config.json
accelerate launch --config_file alst_ulysses_2gpu.yaml finetuning_yarn_128k.py
