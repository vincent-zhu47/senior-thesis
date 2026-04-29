"""
Fine-tuning Qwen3-30B-A3B-Base with QLoRA + YaRN (128k context) + Ring Attention (FSDP2).

Launch with:
    accelerate launch --config_file fsdp2_cp4.yaml new_ft.py

Key architecture decisions
--------------------------
* Ring Attention (Context Parallelism) via FSDP2 is used to shard 128k-token
  sequences across 4 GPUs.  Per TRL docs, this backend requires SDPA attention
  (flash_attention_2 is NOT compatible with FSDP2 ring attention).  If you
  prefer Flash Attention 2, switch to the Ulysses/DeepSpeed backend instead
  (see TRL docs: https://huggingface.co/docs/trl/main/en/distributing_training).
* QLoRA (4-bit NF4 + double quantization) keeps memory footprint manageable.
* YaRN RoPE scaling extends the native context window to 128k tokens.
"""

import os
import glob
import json
import logging
from pathlib import Path

import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from trl import SFTConfig, SFTTrainer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 1.  Constants & paths
# ---------------------------------------------------------------------------
MODEL_NAME = "Qwen/Qwen3-30B-A3B-Base"

# >>> CHANGE THIS to your actual data directory or HF dataset name <<<
DATA_DIR = os.environ.get(
    "TRAIN_DATA_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "training_data", "adj_lists"),
)

OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "./qwen3-30b-a3b-128k-qlora")

MAX_SEQ_LENGTH = 128_000          # global sequence length (128k tokens)
CP_SIZE = 4                       # context-parallelism degree (= num GPUs)
# Each GPU will process MAX_SEQ_LENGTH / CP_SIZE = 32k tokens.


# ---------------------------------------------------------------------------
# 2.  YaRN – RoPE scaling to 128k context
# ---------------------------------------------------------------------------
# YaRN (Yet another RoPE extensioN) modifies the rotary position embeddings
# so the model can attend over positions far beyond its pre-training window.
#
# Key parameters:
#   type            – "yarn" enables the YaRN interpolation method
#   factor          – scaling factor = target_ctx / original_ctx
#                     Qwen3-30B-A3B-Base has a 32 768-token native window,
#                     so factor = 128000 / 32768 ≈ 3.91 → we round to 4.0
#   original_max_position_embeddings – the model's native context length
#
# These are injected into the model config *before* loading weights so that
# the RoPE buffers are built at the correct size from the start.
YARN_CONFIG = {
    "type": "yarn",
    "factor": 4.0,                                # 128k / 32k = 4x extension
    "original_max_position_embeddings": 32768,     # native Qwen3 window
}


# ---------------------------------------------------------------------------
# 3.  QLoRA – 4-bit quantisation config
# ---------------------------------------------------------------------------
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",           # NormalFloat4 quantisation
    bnb_4bit_use_double_quant=True,      # nested / double quantisation
    bnb_4bit_compute_dtype=torch.bfloat16,
)


# ---------------------------------------------------------------------------
# 4.  LoRA adapter config (targeting Qwen's linear projections)
# ---------------------------------------------------------------------------
# Qwen models use these module names for the attention & MLP projections.
# Targeting all of them gives the adapter full expressivity while keeping
# the trainable parameter count small (~1-2 % of the full model).
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=64,
    lora_alpha=128,
    lora_dropout=0.05,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",   # self-attention
        "gate_proj", "up_proj", "down_proj",        # MLP (SwiGLU)
    ],
    bias="none",
)


# ---------------------------------------------------------------------------
# 5.  Data loading – graph adjacency lists
# ---------------------------------------------------------------------------
def load_adjacency_list_dataset(data_dir: str) -> Dataset:
    """
    Load graph adjacency-list files from *data_dir* into a HF Dataset.

    Expected format: each file contains a plain-text representation of a
    graph's adjacency list (one file = one training example).  Accepted
    extensions: .txt, .json, .jsonl.

    For .json / .jsonl files the loader expects either:
      • a JSON string  (the whole file is one text blob), or
      • {"text": "..."} per line (.jsonl).

    Adjust the parsing logic below to match your actual file layout.
    """
    texts: list[str] = []

    # Gather every file in the directory (recursive)
    file_paths = sorted(
        glob.glob(os.path.join(data_dir, "**", "*"), recursive=True)
    )
    file_paths = [p for p in file_paths if os.path.isfile(p)]

    if not file_paths:
        raise FileNotFoundError(
            f"No training files found in {data_dir!r}.  "
            "Set TRAIN_DATA_DIR to the correct path."
        )

    for fp in file_paths:
        ext = Path(fp).suffix.lower()
        with open(fp, "r", encoding="utf-8") as f:
            if ext == ".jsonl":
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    record = json.loads(line)
                    texts.append(record["text"] if isinstance(record, dict) else str(record))
            elif ext == ".json":
                data = json.load(f)
                if isinstance(data, str):
                    texts.append(data)
                elif isinstance(data, list):
                    for item in data:
                        texts.append(item["text"] if isinstance(item, dict) else str(item))
                elif isinstance(data, dict) and "text" in data:
                    texts.append(data["text"])
            else:
                # Default: treat entire file content as one training example
                texts.append(f.read())

    logger.info("Loaded %d adjacency-list examples from %s", len(texts), data_dir)
    return Dataset.from_dict({"text": texts})


# ---------------------------------------------------------------------------
# 6.  Main entry point
# ---------------------------------------------------------------------------
def main() -> None:
    # ---- tokenizer ---------------------------------------------------
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
        model_max_length=MAX_SEQ_LENGTH,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ---- model (QLoRA + YaRN + SDPA) --------------------------------
    # NOTE: We use attn_implementation="sdpa" because FSDP2 Ring Attention
    # (context parallelism) does NOT support flash_attention_2.
    # SDPA still fuses the attention kernel efficiently on modern GPUs.
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",              # required for Ring Attention / CP
        trust_remote_code=True,
        rope_scaling=YARN_CONFIG,                # inject YaRN config at load time
    )

    # Prepare quantised model for LoRA training (freeze base, cast norms)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    model = get_peft_model(model, lora_config)

    trainable, total = model.get_nb_trainable_parameters()
    logger.info(
        "Trainable params: %s / %s (%.2f %%)",
        f"{trainable:,}", f"{total:,}", 100.0 * trainable / total,
    )

    # ---- dataset -----------------------------------------------------
    dataset = load_adjacency_list_dataset(DATA_DIR)

    # ---- training config ---------------------------------------------
    # Ring Attention / Context Parallelism notes:
    #   • cp_size is set in the accelerate YAML (parallelism_config_cp_size).
    #   • pad_to_multiple_of must be >= cp_size * 2 so that every micro-
    #     sequence chunk divides evenly among the CP ranks.
    #   • packing=True is strongly recommended – it fills each 128k window
    #     with as many adjacency-list examples as possible, reducing wasted
    #     padding and maximising GPU utilisation.
    #   • gradient_checkpointing is set to False here because FSDP2
    #     activation checkpointing is enabled in the accelerate config
    #     (fsdp_activation_checkpointing: true).  Do NOT enable both.
    training_args = SFTConfig(
        output_dir=OUTPUT_DIR,

        # --- sequence / context parallelism ---
        max_seq_length=MAX_SEQ_LENGTH,           # 128k global sequence length
        pad_to_multiple_of=CP_SIZE * 2,          # = 8 for cp_size=4 (zigzag ring)
        packing=True,                            # pack multiple examples into one window
        dataset_text_field="text",               # column name in the Dataset

        # --- precision & kernels ---
        bf16=True,
        tf32=True,

        # --- optimiser & schedule ---
        per_device_train_batch_size=1,           # 1 packed 128k sequence per GPU
        gradient_accumulation_steps=4,           # effective batch = 4 * 1 = 4 sequences
        num_train_epochs=3,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        weight_decay=0.01,
        max_grad_norm=1.0,
        optim="paged_adamw_8bit",                # memory-efficient 8-bit AdamW

        # --- checkpointing & logging ---
        gradient_checkpointing=False,            # handled by FSDP2 activation ckpt
        save_strategy="steps",
        save_steps=50,
        save_total_limit=3,
        logging_steps=5,
        report_to="tensorboard",

        # --- misc ---
        seed=42,
        dataloader_num_workers=4,
        dataloader_pin_memory=True,
    )

    # ---- trainer -----------------------------------------------------
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
    )

    # ---- train -------------------------------------------------------
    logger.info("Starting training …")
    trainer.train()

    # ---- save --------------------------------------------------------
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    logger.info("Model + tokenizer saved to %s", OUTPUT_DIR)


if __name__ == "__main__":
    main()
