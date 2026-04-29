#!/bin/bash

#SBATCH -A prio_ql324
#SBATCH --job-name=edge35
#SBATCH --output=edge35_%j.out
#SBATCH --error=edge35_%j.err
#SBATCH --partition=priority_gpu
#SBATCH --gpus=b200:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --mail-user=vincent.zhu@yale.edu
#SBATCH --mail-type=ALL

set -euo pipefail

PROJECT_ROOT="/nfs/roberts/project/pi_ql324/vz47/cpsc4900"
SCRATCH_ROOT="/nfs/roberts/scratch/pi_ql324/vz47/cpsc4900"

cd "$PROJECT_ROOT"

module load miniconda
module --ignore_cache load CUDA/12.8.0
module load GCCcore/13.3.0
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate qwen35_fla

python test.py

export CUDA_HOME="$(dirname "$(dirname "$(which nvcc)")")"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"

export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=expandable_segments:True

# keep caches off home
export XDG_CACHE_HOME="$SCRATCH_ROOT/xdg_cache"
export TMPDIR="/tmp/$USER/${SLURM_JOB_ID:-gen_qwen35}"
export HF_HOME="$SCRATCH_ROOT/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HF_ASSETS_CACHE="$HF_HOME/assets"
export TRANSFORMERS_CACHE="$HF_HUB_CACHE"
export PIP_CACHE_DIR="$SCRATCH_ROOT/pip"
export TORCH_EXTENSIONS_DIR="$SCRATCH_ROOT/torch_extensions"
export TRITON_CACHE_DIR="$SCRATCH_ROOT/triton"
export MPLCONFIGDIR="$SCRATCH_ROOT/matplotlib"

export CC=$(which gcc)
export CXX=$(which g++)

echo "CC=$CC"
echo "CXX=$CXX"
gcc --version | head -1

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

# export TORCH_CUDA_ARCH_LIST="10.0"
# pip install causal-conv1d --force-reinstall --no-build-isolation --no-binary causal-conv1d

# Model / adapter
export BASE_MODEL_ID="Qwen/Qwen3.5-35B-A3B-Base"
export ADAPTER_DIR="./qwen-braingraph-35-edge/final_adapter"

# Output
export OUTPUT_DIR="./generated_graphs/35edge"

# Long-context inference settings
export MAX_SEQ_LEN=200000

# Generation settings
export TOTAL_GRAPHS=10
export BATCH_SIZE=1
export MAX_NEW_TOKENS=200000

export TEMPERATURE=0.3
export TOP_P=0.9
export REPETITION_PENALTY=1.1

# Optional HF auth / cache-only mode
# export HF_TOKEN="hf_xxx"
# export LOCAL_FILES_ONLY=1

echo "===== JOB INFO ====="
echo "Host: $(hostname)"
echo "Start: $(date)"
echo "which python: $(which python)"
echo "python version: $(python -V 2>&1)"
echo "which nvcc: $(which nvcc)"
echo "CUDA_HOME: $CUDA_HOME"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "TMPDIR=$TMPDIR"
nvidia-smi
echo "===================="

python3 - <<'PY'
import torch
print("torch:", torch.__version__)
print("torch cuda:", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device count:", torch.cuda.device_count())
    for i in range(torch.cuda.device_count()):
        print(i, torch.cuda.get_device_name(i))
PY

python -u ./gen_scripts/gen_edge.py

echo "Finished: $(date)"