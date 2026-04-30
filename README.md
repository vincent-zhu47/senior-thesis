# Brain Connectome Graph Generation via LLM Fine-Tuning

This project investigates whether a large language model (LLM) can learn the statistical structure of human brain connectomes and generate novel, realistic connectome graphs. The approach is to fine-tune [Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B-Base) on real structural connectome data (represented as plain-text edge lists) using LoRA adapters, then sample new graphs from the model and evaluate how closely their degree distributions match the training data.

Connectome datasets used include **HCP Task** (400-node parcellation) and **OASIS-3** (124-node parcellation at scale 1).

---

## Repository Layout

```
cpsc4900/
├── benchmark/                # GNN baseline benchmarks on real and synthetic graphs
│   ├── base_params/          # Saved GCN best-checkpoint files (.pkl)
│   ├── data/                 # Benchmark datasets (raw and processed)
│   ├── hidden/               # Held-out test data for evaluation
│   ├── NeuroGraph/           # NeuroGraph library used for baseline GNN training
│   └── results/              # Benchmark output and result summaries
│
├── config/                   # Distributed-training configs (DeepSpeed, FSDP2, Ulysses)
│
├── ft_scripts/               # Fine-tuning scripts (LoRA, Accelerate, Unsloth variants)
│
├── gen_scripts/              # Graph generation, evaluation, and analysis scripts
│
├── slurm/                    # SLURM batch job scripts for the Yale HPC cluster
│
├── training_data/            # Edge-list and adjacency-list training corpora
│   ├── HCPTask/              # HCP Task fMRI connectomes (400 nodes, ~500 subjects)
│   ├── 86_edge_lists/        # OASIS-3 connectomes, 86-node parcellation
│   ├── 124_edge_lists/       # OASIS-3 connectomes, 124-node parcellation
│   ├── adj_lists/            # Adjacency-list format training data
│   ├── oasis3_graphmls_scale1/  # Source GraphML files from OASIS-3
│   └── randomized/           # Randomized-graph baselines
│
├── generated_graphs/         # Output graphs produced by the fine-tuned model
│   ├── 124graphs*/           # 124-node generated graph sets
│   ├── 400node/              # 400-node generated graphs
│   └── generated_adj_lists/  # Adjacency-list format outputs
│
├── finetuned_models/         # Saved LoRA adapter checkpoints
│
├── qwen-braingraph-*/        # Additional model output directories
│
├── distributions/            # Saved degree distribution plots (PNG)
├── results/                  # Evaluation results
├── logs/                     # SLURM job stdout logs
│
├── environment.yml           # Conda environment specification
├── requirements.txt          # pip dependencies
└── create_env.sh             # Script to create the conda environment
```

---
