#!/bin/bash

#SBATCH --job-name=task
#SBATCH --output=final_tune_task_%j.out
#SBATCH --error=final_tune_task_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G
#SBATCH --gpus=b200:4
#SBATCH --partition=gpu_b200
#SBATCH --time=10:00:00
#SBATCH --mail-type=ALL

set -euo pipefail

cd /nfs/roberts/project/pi_ql324/vz47/cpsc4900
source ../../el774/unsorted/b200_fsdp_env/bin/activate

export OMP_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=expandable_segments:True
export CUDA_DEVICE_MAX_CONNECTIONS=1

export MODEL_ID="Qwen/Qwen3-35B-A3B-Base"
export DATA_DIR="training_data/adj_lists"
export OUTPUT_DIR="qwen-braingraph-lora-full-b200"

export MAX_SEQ_LEN=110000
export PER_DEVICE_BATCH_SIZE=1
export GRAD_ACCUM_STEPS=4

export TRAIN_NUM_GRAPHS=1000
export NUM_EPOCHS=6
export LOGGING_STEPS=10
export SAVE_STEPS=25

export CP_SIZE=2
export DP_SHARD_SIZE=2

SCRIPT="ft_scripts/finetune_b200.py"

[[ -f "$SCRIPT" ]] || {
  echo "Missing training script: $(pwd)/$SCRIPT"
  ls -1
  exit 1
}

accelerate launch \
  --multi_gpu \
  --num_processes 4 \
  --num_machines 1 \
  --dynamo_backend no \
  --num_cpu_threads_per_process 2 \
  --mixed_precision bf16 \
  "$SCRIPT"