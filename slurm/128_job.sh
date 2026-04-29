#!/bin/bash

# ================================================================
# SLURM directives — request 2x H200 GPUs, 256 GB RAM
# ================================================================
#SBATCH --job-name=128k-yarn
#SBATCH --output=log_128k_yarn.txt
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=15
#SBATCH --mem=256G
#SBATCH --gpus=b200:2
#SBATCH --partition=gpu_b200
#SBATCH --time=1:00:00
#SBATCH --mail-type=ALL

# ================================================================
# Environment setup
# ================================================================
source .venv/bin/activate
module load CUDA/12.6.0

# Avoid Triton cache collisions across jobs
export TRITON_CACHE_DIR="/tmp/triton_cache_${SLURM_JOB_ID}"

# Let PyTorch CUDA allocator expand segments on-demand instead of
# failing early — critical for 128K-length activations.
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

# ================================================================
# Generate the accelerate config YAML inline
# ================================================================
# This avoids a stale/missing config file.  Key settings:
#
#   distributed_type: DEEPSPEED
#       Uses DeepSpeed as the backend (ZeRO-3 via ds_config.json).
#
#   zero_stage: 3
#       Partitions optimizer states, gradients, AND parameters across
#       GPUs — necessary to fit a 30B (A3B MoE) model on 2 GPUs.
#
#   deepspeed_config_file: ds_config.json
#       Points to the ZeRO-3 config with CPU optimizer offload.
#
#   parallelism_config_sp_size: 2
#       Ulysses Sequence Parallelism degree.  Each 128K sequence is
#       split into 2 chunks (one per GPU) along the sequence dim.
#       Each GPU computes attention on its local chunk and exchanges
#       KV projections via all-to-all collectives.  This cuts the
#       per-GPU activation memory roughly in half.
#
#   parallelism_config_sp_backend: deepspeed
#       Use DeepSpeed's native Ulysses SP all-to-all implementation.
#
#   parallelism_config_sp_seq_length_is_variable: true
#       Required when packing variable-length samples into a window.
#
#   parallelism_config_sp_attn_implementation: flash_attention_2
#       Each SP rank computes its local attention with FlashAttention-2.
#
#   parallelism_config_dp_shard_size: 1
#       With only 2 GPUs fully consumed by SP, there is no additional
#       data-parallel sharding dimension.
#
#   seq_parallel_communication_data_type: bf16
#       All-to-all SP collectives use bf16 to match training precision.
#
#   num_processes: 2
#       Total GPU count (must equal dp_replicate * dp_shard * sp_size).

cat > /tmp/ulysses_2gpu_${SLURM_JOB_ID}.yaml <<'YAML'
compute_environment: LOCAL_MACHINE
debug: false
deepspeed_config:
  deepspeed_config_file: ds_config.json
  zero_stage: 3
  seq_parallel_communication_data_type: bf16
distributed_type: DEEPSPEED
mixed_precision: bf16
num_machines: 1
num_processes: 2
parallelism_config:
  parallelism_config_dp_replicate_size: 1
  parallelism_config_dp_shard_size: 1
  parallelism_config_tp_size: 1
  parallelism_config_sp_size: 2
  parallelism_config_sp_backend: deepspeed
  parallelism_config_sp_seq_length_is_variable: true
  parallelism_config_sp_attn_implementation: flash_attention_2
YAML

# ================================================================
# Launch training
# ================================================================
# accelerate launch reads the YAML and:
#   1. Spawns 2 processes (one per GPU)
#   2. Initialises DeepSpeed ZeRO-3 with ds_config.json
#   3. Enables Ulysses SP (degree=2) via the parallelism_config block
#   4. Each rank loads a 4-bit quantized shard of the model
#
# --config_file : path to the accelerate YAML generated above
# 128_tune.py   : the training script

accelerate launch \
    --config_file "/tmp/ulysses_2gpu_${SLURM_JOB_ID}.yaml" \
    128_tune.py
