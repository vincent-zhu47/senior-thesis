"""
Fine-tuning Qwen3-30B-A3B with:
  - QLoRA (4-bit NF4 via BitsAndBytes) + FlashAttention-2
  - YaRN RoPE scaling to extend context from 32K -> 128K
  - DeepSpeed ZeRO-3 (optimizer offload to CPU)
  - Ulysses Sequence Parallelism (degree=2, via accelerate config)

Data: .txt files in adj_lists/, each a 1000-node brain connectome
      in range-compressed adjacency list format.

Launch:
  bash 128_job.sh          # SLURM submission
  # or directly:
  accelerate launch --config_file ulysses_2gpu.yaml 128_tune.py
"""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import glob
import torch
from datasets import Dataset
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from trl import SFTTrainer, SFTConfig
from peft import LoraConfig, prepare_model_for_kbit_training

# ================================================================
# 1. Constants
# ================================================================
MODEL_ID = "Qwen/Qwen3-30B-A3B"
OUTPUT_DIR = "./qwen-braingraph-yarn128k"
DATA_DIR = "./adj_lists"
MAX_SEQ_LENGTH = 131_072  # 128K tokens

# ================================================================
# 2. Data — graph adjacency list loader
# ================================================================
# Each .txt file contains a 1000-node brain connectome stored as a
# range-compressed adjacency list, e.g.:
#   {
#     1:[2-4,12,42,515,518,520],
#     ...
#     1000:[]
#   }
#
# We wrap each file in a short header so the model sees a
# self-contained training example, terminated by the EOS token.


def load_adjlist_dataset(data_dir: str) -> Dataset:
    """Read all .txt adjacency-list files into a HuggingFace Dataset."""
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


print("Loading dataset ...")
dataset = load_adjlist_dataset(DATA_DIR)
dataset = dataset.train_test_split(test_size=0.05, seed=42)
print(f"Train: {len(dataset['train'])}  |  Val: {len(dataset['test'])}")

# ================================================================
# 3. Tokenizer
# ================================================================
print("Loading tokenizer ...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token

# ================================================================
# 4. Model config — inject YaRN rope_scaling for 128K context
# ================================================================
# Qwen3-30B-A3B natively supports 32768 positions.  A YaRN factor
# of 4.0 extends this to 32768 * 4 = 131072 tokens.
print("Preparing model config with YaRN 128K ...")
config = AutoConfig.from_pretrained(MODEL_ID, trust_remote_code=True)

config.rope_scaling = {
    "rope_type": "yarn",
    "factor": 4.0,
    "original_max_position_embeddings": 32768,
}
config.max_position_embeddings = 131072  # 32768 * 4

# Ensure rope_theta is preserved (Qwen3 uses 1e6 by default)
if getattr(config, "rope_theta", None) is None:
    config.rope_theta = 1_000_000.0

# ================================================================
# 5. QLoRA quantization config (4-bit NF4)
# ================================================================
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
    # quant_storage must be bf16 for ZeRO-3 compatibility — it tells
    # DeepSpeed what dtype the quantized weight shards are stored in.
    bnb_4bit_quant_storage=torch.bfloat16,
)

# ================================================================
# 6. Load model with FlashAttention-2 + 4-bit quantization
# ================================================================
print("Loading Qwen3-30B-A3B (4-bit QLoRA + FA2) ...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    config=config,
    quantization_config=bnb_config,
    attn_implementation="flash_attention_2",
    torch_dtype=torch.bfloat16,
    trust_remote_code=True,
)

# Prepare quantized model for LoRA training:
#   - casts layernorm to fp32 for stability
#   - enables input gradient on the embedding layer
#   - disables the KV cache (incompatible with grad checkpointing)
model = prepare_model_for_kbit_training(
    model, use_gradient_checkpointing=True
)
model.config.use_cache = False

# ================================================================
# 7. LoRA — target all linear projections (attention + MoE experts)
# ================================================================
peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",   # attention
        "gate_proj", "up_proj", "down_proj",        # MLP / MoE experts
    ],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

# ================================================================
# 8. Training arguments (SFTConfig)
# ================================================================
# Notes:
#   - max_length=131072 allows full 128K sequences without truncation.
#   - packing=True bins multiple short samples into one 128K window.
#   - pad_to_multiple_of=2 ensures sequence length is divisible by the
#     Ulysses SP degree (2), which is required for even splitting.
#   - DeepSpeed config is supplied externally via the accelerate yaml
#     (which points to ds_config.json).
training_args = SFTConfig(
    output_dir=OUTPUT_DIR,

    # --- Batch / accumulation ---
    per_device_train_batch_size=1,
    gradient_accumulation_steps=32,

    # --- Learning rate ---
    learning_rate=5e-5,
    lr_scheduler_type="cosine",
    warmup_steps=15,

    # --- Steps & logging ---
    max_steps=500,
    logging_steps=5,
    save_strategy="steps",
    save_steps=100,
    eval_strategy="steps",
    eval_steps=100,

    # --- Precision (must match ds_config.json) ---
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
    pad_to_multiple_of=2,  # must equal Ulysses SP degree

    # --- DataLoader ---
    dataloader_num_workers=4,
    dataloader_pin_memory=True,

    # --- Fused kernels for memory/speed ---
    use_liger_kernel=True,
)

# ================================================================
# 9. Trainer
# ================================================================
trainer = SFTTrainer(
    model=model,
    train_dataset=dataset["train"],
    eval_dataset=dataset["test"],
    peft_config=peft_config,
    processing_class=tokenizer,
    args=training_args,
)

# ================================================================
# 10. Train & save
# ================================================================
print("=== GPU Memory Before Training ===")
for i in range(torch.cuda.device_count()):
    alloc = torch.cuda.memory_allocated(i) / 1e9
    reserved = torch.cuda.memory_reserved(i) / 1e9
    total = torch.cuda.get_device_properties(i).total_memory / 1e9
    print(
        f"  GPU {i}: {alloc:.2f} GiB alloc, "
        f"{reserved:.2f} GiB reserved, {total:.2f} GiB total"
    )
print("==================================")

print("Starting fine-tuning ...")
trainer.train()

peak = torch.cuda.max_memory_allocated() / 1e9
print(f"Peak VRAM: {peak:.1f} GB")

print("Saving final LoRA adapter ...")
trainer.model.save_pretrained(os.path.join(OUTPUT_DIR, "final_adapter"))
tokenizer.save_pretrained(os.path.join(OUTPUT_DIR, "final_adapter"))
print("Done!")
