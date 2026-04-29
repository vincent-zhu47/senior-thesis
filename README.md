# Brain Connectome Graph Generation via LLM Fine-Tuning

This project investigates whether a large language model (LLM) can learn the statistical structure of human brain connectomes and generate novel, realistic connectome graphs. The approach is to fine-tune [Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B-Base) on real structural connectome data (represented as plain-text edge lists) using LoRA adapters, then sample new graphs from the model and evaluate how closely their degree distributions match the training data.

Connectome datasets used include **HCP Task** (400-node parcellation) and **OASIS-3** (124-node parcellation at scale 1).

---

## Repository Layout

```
cpsc4900/
├── config/                   # Distributed-training configs
│   ├── ds_config.json        # DeepSpeed ZeRO-2 config
│   ├── ds_zero3_config.json  # DeepSpeed ZeRO-3 config
│   ├── alst_ulysses_2gpu.yaml
│   └── fsdp2_cp4.yaml        # FSDP2 config for multi-GPU runs
│
├── ft_scripts/               # Fine-tuning scripts (various experiments)
│   ├── finetuning.py         # Baseline LoRA fine-tune on HCPTask (Qwen3-30B)
│   ├── finetuning_v2.py      # Updated training loop
│   ├── finetuning_35.py      # Fine-tune on 35-edge subset
│   ├── finetuning_accelerated.py  # Multi-GPU with Accelerate
│   ├── finetuning_yarn_128k.py    # Extended context (YaRN, 128k tokens)
│   ├── 128_tune.py / single_128.py  # 128-node experiments
│   ├── 400fine.py            # 400-node fine-tune with Accelerator
│   ├── finetune_b200.py / finetune_b200_v3.py  # B200 GPU variants
│   ├── new_ft.py             # Latest fine-tuning iteration
│   └── unsloth_tune.py       # Unsloth-accelerated training
│
├── gen_scripts/              # Graph generation & evaluation scripts
│   ├── generate_graph.py     # Inference: generate edge lists from fine-tuned model
│   ├── generate_graph_v2.py / generate_graphs_v2.py  # Batch generation variants
│   ├── generate_adj_lists_v3.py  # Generate adjacency-list format output
│   ├── gen_edge.py           # Edge-level generation helper
│   ├── convert_data.py       # Convert GraphML (OASIS-3) → CSV edge lists
│   ├── degree_distribution.py / degree_dist*.py  # Degree distribution plots
│   ├── all_graphs_dist.py    # Overlay distributions for multiple graph sets
│   ├── kl_divergence.py / kl_divergence_86_124.py  # KL divergence evaluation
│   ├── clustering_coefficient.py  # Clustering coefficient analysis
│   ├── neurograph.py         # NeuroGraph dataset loader (HCPGender baseline)
│   └── test.py               # Ad-hoc testing
│
├── slurm/                    # SLURM batch job scripts for the Yale HPC cluster
│   ├── my_job1.sh – my_job4.sh   # Fine-tuning jobs
│   ├── my_job_400fine.sh     # 400-node fine-tuning job
│   ├── generate_job.sh / generate_job_2.sh  # Graph generation jobs
│   ├── 128_job.sh            # 128-node job
│   ├── fine35.sh             # 35-edge fine-tuning job
│   ├── gen_edge.sh / neuro_gen.sh  # Edge & NeuroGraph generation jobs
│   ├── launch_ft.sh          # General-purpose fine-tune launcher
│   ├── yarn_finetune.sh      # YaRN context-extension job
│   └── final.sh              # Final experiment run
│
├── training_data/            # Edge-list training corpora
│   ├── HCPTask/              # HCP Task fMRI connectomes (400 nodes, ~500 subjects)
│   ├── 86_edge_lists/        # OASIS-3 connectomes, 86-node parcellation
│   ├── 124_edge_lists/       # OASIS-3 connectomes, 124-node parcellation
│   ├── adj_lists/            # Adjacency-list format training data
│   ├── data/                 # Raw NeuroGraph downloads
│   ├── oasis3_graphmls_scale1/  # Source GraphML files from OASIS-3
│   ├── randomized/           # Randomized-graph baselines
│   └── reg/                  # Registration-aligned variants
│
├── generated_graphs/         # Output graphs produced by the fine-tuned model
│   ├── 124graphs/ / 124graphs_2/ / 124graphs_3/  # 124-node generated sets
│   ├── 400node/              # 400-node generated graphs
│   ├── 35edge/               # 35-edge constrained graphs
│   ├── gen_2/                # Second generation batch
│   ├── generated_adj_lists/  # Adjacency-list format outputs
│   ├── graphs/               # Miscellaneous generated graphs
│   └── testing_graphs/       # Graphs used for evaluation
│
├── finetuned_models/         # Saved LoRA adapter checkpoints
│   └── qwen-braingraph-lora*/  # Named experiment checkpoints
│
├── qwen-braingraph-*/        # Additional model output directories
│   (35-edge, 35-task, 3-task, lora1-35, lora-full-b200, etc.)
│
├── distributions/            # Saved degree distribution plots (PNG)
├── results/                  # Evaluation results (e.g., clustering_results.csv)
├── logs/                     # SLURM job stdout logs
│
├── environment.yml           # Conda environment specification
├── requirements.txt          # pip dependencies
└── create_env.sh             # Script to create the conda environment
```

---

## Setup

```bash
# Using conda (recommended)
bash create_env.sh

# Or with pip inside an existing venv
pip install -r requirements.txt
```

Key dependencies: `torch`, `transformers`, `peft`, `trl`, `bitsandbytes`, `accelerate`, `datasets`, `networkx`, `unsloth`.

---

## Workflow

1. **Prepare data** — `gen_scripts/convert_data.py` converts raw GraphML files to CSV edge lists consumed by training.
2. **Fine-tune** — run a script from `ft_scripts/` (or submit a SLURM job from `slurm/`) to train LoRA adapters on top of Qwen3-30B.
3. **Generate** — run `gen_scripts/generate_graph.py` (or a generation SLURM job) to sample new edge lists from the fine-tuned model.
4. **Evaluate** — use `gen_scripts/kl_divergence.py` and `degree_dist*.py` to compare generated graph statistics against the training distribution.
