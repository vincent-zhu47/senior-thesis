"""
Single-GPU fine-tuning of Qwen3-30B-A3B with every compatible
TRL memory-saving technique enabled:

  1. QLoRA 4-bit NF4 (double quantization)
  2. FlashAttention-2
  3. YaRN RoPE scaling (32K -> 128K)
  4. Gradient checkpointing (recompute activations in backward pass)
  5. Activation offloading (spill activations to CPU RAM between fwd/bwd)
  6. Liger Kernel (fused Triton kernels — ~60% activation memory savings)
  7. Packing with bfd_split strategy (no wasted padding, no lost tokens)
  8. Pad-to-multiple for hardware-aligned tensor shapes

Techniques intentionally NOT used (incompatible or N/A):
  - Padding-free: conflicts with packing
  - DeepSpeed ZeRO / Ulysses SP: requires multiple GPUs
  - ds3_gather_for_generation / vllm_sleep_mode: online methods only

Launch:
  python single_128.py
  # or via SLURM — see bottom of file for example sbatch header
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
OUTPUT_DIR = "./qwen-braingraph-yarn128k-1gpu"
DATA_DIR = "./adj_lists"
MAX_SEQ_LENGTH = 131_072  # 128K tokens

# ================================================================
# 2. Data — graph adjacency list loader
# ================================================================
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
# 4. Model config — YaRN rope_scaling for 128K context
# ================================================================
print("Preparing model config with YaRN 128K ...")
config = AutoConfig.from_pretrained(MODEL_ID, trust_remote_code=True)

config.rope_scaling = {
    "rope_type": "yarn",
    "factor": 4.0,
    "original_max_position_embeddings": 32768,
}
config.max_position_embeddings = 131072

if getattr(config, "rope_theta", None) is None:
    config.rope_theta = 1_000_000.0

# ================================================================
# 5. QLoRA 4-bit quantization
# ================================================================
# Memory technique 1: 4-bit NF4 quantization with double quant
# reduces model footprint from ~60 GB (bf16) to ~15-17 GB.
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

# ================================================================
# 6. Load model — FlashAttention-2 + 4-bit
# ================================================================
# Memory technique 2: FlashAttention-2 computes attention in tiled
# blocks without materialising the full N×N attention matrix,
# reducing attention memory from O(N^2) to O(N).
print("Loading Qwen3-30B-A3B (4-bit QLoRA + FA2) ...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    config=config,
    quantization_config=bnb_config,
    attn_implementation="flash_attention_2",
    torch_dtype=torch.bfloat16,
    trust_remote_code=True,
)

# Memory technique 3: prepare_model_for_kbit_training
# Casts layernorms to fp32, enables embedding input grads, and
# sets up gradient checkpointing hooks on quantized layers.
model = prepare_model_for_kbit_training(
    model, use_gradient_checkpointing=True
)
model.config.use_cache = False

# ================================================================
# 7. LoRA config — attention + MoE expert projections
# ================================================================
# Memory technique 4 (PEFT): Only ~0.3% of parameters are trainable.
# Optimizer states are proportionally tiny.
peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

# ================================================================
# 8. Training arguments — every compatible memory optimisation
# ================================================================
training_args = SFTConfig(
    output_dir=OUTPUT_DIR,

    # --- Batch / accumulation ---
    # Batch size 1 is the minimum; gradient accumulation compensates
    # for effective batch size.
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

    # --- Precision ---
    fp16=False,
    bf16=True,

    # ---------------------------------------------------------
    # Memory technique 5: Gradient checkpointing
    # Trades compute for memory — recomputes activations during
    # the backward pass instead of storing them all. Roughly
    # halves activation memory at the cost of ~30% more compute.
    # ---------------------------------------------------------
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},

    # ---------------------------------------------------------
    # Memory technique 6: Activation offloading
    # Moves saved activation tensors to CPU RAM between the
    # forward and backward passes using async CUDA streams.
    # Combined with gradient checkpointing, this means only
    # the small set of checkpoint-boundary activations are
    # offloaded, keeping the overhead manageable.
    # ---------------------------------------------------------
    activation_offloading=True,

    # ---------------------------------------------------------
    # Memory technique 7: Liger Kernel
    # Replaces standard HF kernels (cross-entropy, RMSNorm,
    # SwiGLU, RoPE, etc.) with fused Triton implementations.
    # Documented to reduce activation memory by ~60% and
    # increase throughput by ~20%.
    # ---------------------------------------------------------
    use_liger_kernel=True,

    # ---------------------------------------------------------
    # Memory technique 8: Packing with bfd_split
    # Bins variable-length samples into full max_length windows
    # so no GPU cycles are wasted on padding tokens.
    # "bfd_split" (Best-Fit Decreasing with splitting) preserves
    # ALL tokens — overflow samples are split across bins rather
    # than discarded, unlike plain "bfd".
    # ---------------------------------------------------------
    packing=True,
    packing_strategy="bfd_split",

    # ---------------------------------------------------------
    # Memory technique 9: Pad-to-multiple
    # Rounds sequence lengths to the nearest multiple of 64.
    # Ensures tensor dimensions are hardware-friendly for GPU
    # warp scheduling and memory alignment.
    # ---------------------------------------------------------
    pad_to_multiple_of=64,

    # --- SFT-specific ---
    dataset_text_field="text",
    max_length=MAX_SEQ_LENGTH,

    # --- Optimizer ---
    optim="adamw_torch",
    max_grad_norm=0.3,

    # --- DataLoader ---
    dataloader_num_workers=4,
    dataloader_pin_memory=True,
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

print("Starting single-GPU fine-tuning ...")
trainer.train()

peak = torch.cuda.max_memory_allocated() / 1e9
print(f"Peak VRAM: {peak:.1f} GB")

print("Saving final LoRA adapter ...")
trainer.model.save_pretrained(os.path.join(OUTPUT_DIR, "final_adapter"))
tokenizer.save_pretrained(os.path.join(OUTPUT_DIR, "final_adapter"))
print("Done!")
