"""
Fine-tuning Qwen3-30B-A3B with QLoRA + YaRN 128K context + FlashAttention-2
+ DeepSpeed ZeRO-3 + Ulysses Sequence Parallelism.

Data format: directory of .txt files, each containing a 1000-node brain connectome
graph in range-compressed adjacency list format, e.g.:

  {
    1:[2-4,12,42,515,518,520],
    2:[3,4,8,12,13,15-17,19,23],
    ...
    1000:[]
  }

Launch (2-GPU Ulysses SP):
  accelerate launch --config_file alst_ulysses_2gpu.yaml finetuning_yarn_128k.py

Requirements:
  - DeepSpeed >= 0.18.1
  - Accelerate >= 1.12.0
"""

import os
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
import glob
import torch
from datasets import Dataset

from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
)
from trl import SFTTrainer, SFTConfig
from peft import LoraConfig

# ============================================================
# 1. Configuration
# ============================================================
MODEL_ID = "Qwen/Qwen3-30B-A3B-Base"
OUTPUT_DIR = "./qwen-braingraph-yarn128k"
MAX_SEQ_LENGTH = 131072 

DATA_DIR = "./adj_lists"

# ============================================================
# 2. Data Preparation
# ============================================================
#
# Each .txt file in DATA_DIR is a 1000-node brain connectome graph stored as a
# range-compressed adjacency list.  The raw file looks like:
#
#   {
#     1:[2-4,12,42,515,518,520],
#     2:[3,4,8,12,13,15-17,19,23],
#     ...
#     1000:[]
#   }
#
# The loader reads the file verbatim and wraps it in a short header so the
# model sees a self-contained training string:
#
#   Below is a structural human brain connectome graph of 1000 nodes
#   represented as a range-compressed adjacency list.
#
#   ### Adjacency List:
#   {
#     1:[2-4,12,42,515,518,520],
#     ...
#     1000:[]
#   }
#   <|endoftext|>
#
def load_adjlist_dataset(data_dir: str) -> Dataset:
    """Load .txt range-adjacency-list files into a HF Dataset."""
    files = sorted(glob.glob(os.path.join(data_dir, "*.txt")))
    if not files:
        raise ValueError(f"No .txt files found in {data_dir}")

    samples = []
    for fp in files:
        with open(fp, "r", encoding="utf-8") as f:
            content = f.read()

        text = (
            "Below is a structural human brain connectome graph of 1000 nodes "
            "represented as a range-compressed adjacency list.\n\n"
            "### Adjacency List:\n"
            f"{content}\n<|endoftext|>"
        )
        samples.append({"text": text})

    return Dataset.from_list(samples)


print("Loading dataset...")
dataset = load_adjlist_dataset(DATA_DIR)

dataset = dataset.train_test_split(test_size=0.05, seed=42)
print(f"Train: {len(dataset['train'])}  |  Val: {len(dataset['test'])}")

# ============================================================
# 3. Model & Tokenizer — YaRN 128K + Flash Attention 2 + QLoRA
# ============================================================
print("Loading tokenizer and model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token

# --- Inject YaRN rope_scaling into the config before loading weights ---
config = AutoConfig.from_pretrained(MODEL_ID, trust_remote_code=True)
config.rope_scaling = {
    "rope_type": "yarn",
    "factor": 1.25,
    "original_max_position_embeddings": 32768,
}
config.max_position_embeddings = 40960  # 32768 * 1.25
# Ensure rope_theta is set (required by YaRN parameter computation)
if getattr(config, "rope_theta", None) is None:
    config.rope_theta = 1000000.0

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    config=config,
    attn_implementation="flash_attention_2",
    torch_dtype=torch.bfloat16,
    trust_remote_code=True,
)

model.config.use_cache = False  # incompatible with gradient checkpointing

# ============================================================
# 4. LoRA Configuration
# ============================================================
peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",  # attention
        "gate_proj", "up_proj", "down_proj",       # MLP / MoE experts
    ],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

# ============================================================
# 5. Training Arguments
# ============================================================
training_args = SFTConfig(
    output_dir=OUTPUT_DIR,

    # --- Batch / accumulation ---
    per_device_train_batch_size=1,
    gradient_accumulation_steps=32, 

    # --- Learning rate ---
    learning_rate=5e-5,  # conservative for long-context LoRA
    lr_scheduler_type="cosine",
    warmup_steps=15,  # ~3% of 500 steps

    # --- Steps & logging ---
    max_steps=500,
    logging_steps=5,
    save_strategy="steps",
    save_steps=100,
    eval_strategy="steps",
    eval_steps=100,

    # --- Precision ---
    fp16=False,
    bf16=True,

    # --- Memory optimizations ---
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    optim="adamw_torch",
    max_grad_norm=0.3,

    # --- SFT-specific ---
    dataset_text_field="text",
    max_length=MAX_SEQ_LENGTH,
    packing=True,
    pad_to_multiple_of=2,  # must equal sp_size

    # --- DataLoader ---
    dataloader_num_workers=4,
    dataloader_pin_memory=True,

    use_liger_kernel=True,
)

# ============================================================
# 6. Trainer
# ============================================================
trainer = SFTTrainer(
    model=model,
    train_dataset=dataset["train"],
    eval_dataset=dataset["test"],
    peft_config=peft_config,
    processing_class=tokenizer,
    args=training_args,
)

# ============================================================
# 7. Train & Save
# ============================================================
print("=== GPU Memory Before Training ===")
for i in range(torch.cuda.device_count()):
    alloc = torch.cuda.memory_allocated(i) / 1e9
    reserved = torch.cuda.memory_reserved(i) / 1e9
    total = torch.cuda.get_device_properties(i).total_memory / 1e9
    print(f"  GPU {i}: {alloc:.2f} GiB allocated, {reserved:.2f} GiB reserved, {total:.2f} GiB total")
print("==================================")

print("Starting fine-tuning...")
trainer.train()

print(f"Peak VRAM: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")

print("Saving final LoRA adapter...")
trainer.model.save_pretrained(os.path.join(OUTPUT_DIR, "final_adapter"))
tokenizer.save_pretrained(os.path.join(OUTPUT_DIR, "final_adapter"))
print("Done!")
