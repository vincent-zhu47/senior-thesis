#!/bin/bash
# ---------------------------------------------------------------------------
# Launch fine-tuning: Qwen3-30B-A3B + QLoRA + YaRN 128k + Ring Attention
# ---------------------------------------------------------------------------
# Usage:
#   bash launch_ft.sh
#
# Prerequisites:
#   pip3 install torch>=2.4 transformers>=4.48 accelerate>=1.11.0 \
#               peft trl bitsandbytes datasets tensorboard
# ---------------------------------------------------------------------------

#SBATCH --job-name=new
#SBATCH --output=new_tune_%j.out
#SBATCH --error=new_tune_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G
#SBATCH --gpus=b200:1
#SBATCH --partition=gpu_b200
#SBATCH --time=1:00:00
#SBATCH --mail-type=ALL

set -euo pipefail
source .venv/bin/activate

# Optional: override data / output paths
export TRAIN_DATA_DIR="${TRAIN_DATA_DIR:-./training_data/adj_lists}"
export OUTPUT_DIR="${OUTPUT_DIR:-./qwen3-30b-a3b-128k-qlora}"

# NCCL tuning for multi-GPU on a single node
export NCCL_P2P_DISABLE=0
export NCCL_IB_DISABLE=1

accelerate launch \
    --config_file fsdp2_cp4.yaml \
    new_ft.py
