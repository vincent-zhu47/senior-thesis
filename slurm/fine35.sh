#!/bin/bash

#SBATCH -A prio_ql324
#SBATCH --job-name=fine35
#SBATCH --output=fine_35.out
#SBATCH --error=fine_35.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G
#SBATCH --gpus=b200:4
#SBATCH --partition=priority_gpu
#SBATCH --time=01:00:00
#SBATCH --mail-type=ALL

set -euo pipefail

PROJECT_ROOT="/nfs/roberts/project/pi_ql324/vz47/cpsc4900"
SCRATCH_ROOT="/nfs/roberts/scratch/pi_ql324/vz47/cpsc4900"

PRELOADED_MODEL_DIR="/nfs/roberts/project/pi_ql324/el774/thesis/models_base/Qwen3.5-35B-A3B-Base"

cd "$PROJECT_ROOT"

module load miniconda
module --ignore_cache load CUDA/12.8.0
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /nfs/roberts/project/pi_ql324/el774/thesis/ycrc_conda/envs/qwen35_fla

export CUDA_HOME
CUDA_HOME="$(dirname "$(dirname "$(which nvcc)")")"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"

export XDG_CACHE_HOME="$SCRATCH_ROOT/xdg_cache"
export TMPDIR="/tmp/$USER/${SLURM_JOB_ID:-qwen35_full}"

export HF_HOME="$SCRATCH_ROOT/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HF_ASSETS_CACHE="$HF_HOME/assets"
export TRANSFORMERS_CACHE="$HF_HUB_CACHE"

export PIP_CACHE_DIR="$SCRATCH_ROOT/pip"
export TORCH_EXTENSIONS_DIR="$SCRATCH_ROOT/torch_extensions"
export TRITON_CACHE_DIR="$SCRATCH_ROOT/triton"
export MPLCONFIGDIR="$SCRATCH_ROOT/matplotlib"

mkdir -p \
  "$XDG_CACHE_HOME" \
  "$TMPDIR" \
  "$HF_HUB_CACHE" \
  "$HF_DATASETS_CACHE" \
  "$HF_ASSETS_CACHE" \
  "$PIP_CACHE_DIR" \
  "$TORCH_EXTENSIONS_DIR" \
  "$TRITON_CACHE_DIR" \
  "$MPLCONFIGDIR"

export OMP_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=expandable_segments:True
export CUDA_DEVICE_MAX_CONNECTIONS=1

# Force local/offline model loading
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

# Point your training script at the local model directory.
# from_pretrained() accepts a local path, so this can replace the HF repo ID.
export MODEL_ID="$PRELOADED_MODEL_DIR"

export DATA_DIR="$PROJECT_ROOT/training_data/reg"
export OUTPUT_DIR="$PROJECT_ROOT/qwen-braingraph-35-adj"

export MAX_SEQ_LEN=260000
export PER_DEVICE_BATCH_SIZE=1
export GRAD_ACCUM_STEPS=4

export TRAIN_NUM_GRAPHS=0
export NUM_EPOCHS=3
export LOGGING_STEPS=200
export SAVE_STEPS=1000

export CP_SIZE=2
export DP_SHARD_SIZE=2

# Shuffle rows in training graphs
export SHUFFLE_SOURCE_ROWS=1

SCRIPT="$PROJECT_ROOT/scripts/finetune/finetune_task.py"

[[ -f "$SCRIPT" ]] || {
  echo "Missing training script: $SCRIPT"
  ls -1 "$PROJECT_ROOT"
  exit 1
}

[[ -d "$PRELOADED_MODEL_DIR" ]] || {
  echo "Missing preloaded model directory: $PRELOADED_MODEL_DIR"
  exit 1
}

[[ -f "$PRELOADED_MODEL_DIR/config.json" ]] || {
  echo "config.json not found in: $PRELOADED_MODEL_DIR"
  exit 1
}

echo "===== SANITY CHECK ====="
echo "which python: $(which python)"
echo "python version: $(python -V 2>&1)"
echo "which nvcc: $(which nvcc)"
echo "CUDA_HOME: $CUDA_HOME"
echo "TMPDIR: $TMPDIR"
echo "MODEL_ID (local path): $MODEL_ID"
echo "Listing model dir:"
ls -lh "$PRELOADED_MODEL_DIR" | head -50
echo "========================"

python - <<'PY'
import os, sysconfig, torch, triton, fla
inc = sysconfig.get_paths().get("include")
print("torch:", torch.__version__)
print("torch cuda:", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
print("triton:", triton.__version__)
print("fla: OK")
print("python include:", inc)
print("Python.h exists:", os.path.exists(os.path.join(inc, "Python.h")) if inc else False)
print("MODEL_ID:", os.environ["MODEL_ID"])
print("MODEL_ID exists:", os.path.exists(os.environ["MODEL_ID"]))
if torch.cuda.is_available():
    print("device count:", torch.cuda.device_count())
    for i in range(torch.cuda.device_count()):
        print(i, torch.cuda.get_device_name(i))
PY

python -m accelerate.commands.launch \
  --multi_gpu \
  --num_processes 4 \
  --num_machines 1 \
  --dynamo_backend no \
  --num_cpu_threads_per_process 2 \
  --mixed_precision bf16 \
  "$SCRIPT"