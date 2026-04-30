#!/bin/bash

#SBATCH -A prio_ql324
#SBATCH --partition=priority_gpu
#SBATCH --gpus=b200:1
#SBATCH --job-name=bench_synth
#SBATCH --output=bench_synth_%j.out
#SBATCH --error=bench_synth_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --mail-user=vincent.zhu@yale.edu
#SBATCH --mail-type=ALL

set -euo pipefail

source /nfs/roberts/project/pi_ql324/el774/thesis/.venv_bench/bin/activate
cd /nfs/roberts/project/pi_ql324/vz47/cpsc4900/benchmark/NeuroGraph

export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false

DATASET="task" # loaded only for num_features/num_classes; not used for splits
MODEL="GCNConv" # options: APPNP, MLP, GCNConv, GINConv, SAGEConv, GraphConv, TransformerConv, ChebConv, GATConv, SGConv, GeneralConv
RUNS=10
SEED=123

python -c "import torch; print('cuda available:', torch.cuda.is_available()); print('device count:', torch.cuda.device_count())"
nvidia-smi

python main.py \
  --dataset "${DATASET}" \
  --model "${MODEL}" \
  --device cuda \
  --batch_size 16 \
  --hidden 64 \
  --hidden_mlp 64 \
  --epochs 100 \
  --lr 1e-5 \
  --weight_decay 0.0005 \
  --dropout 0.5 \
  --runs "${RUNS}" \
  --seed "${SEED}" \
  --synth_train_real_val_synth_test \
  --val_dataset task \
  --synthetic_data_dir /nfs/roberts/project/pi_ql324/el774/thesis/data/outputs
