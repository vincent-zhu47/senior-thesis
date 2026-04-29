import os
import glob
import torch
from datasets import Dataset
from accelerate import Accelerator

from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from trl import SFTTrainer, SFTConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

# ==========================================
# 1. Initialize Accelerator for distributed training
# ==========================================
# Launch with: accelerate launch --multi_gpu --num_processes <NUM_GPUS> finetuning_accelerated.py
# Or configure first: accelerate config  (then just: accelerate launch finetuning_accelerated.py)
accelerator = Accelerator()

# ==========================================
# 2. Configuration
# ==========================================
MODEL_ID = "Qwen/Qwen3-30B-A3B-Base"
DATA_DIR = "./training_data/HCPTask"
OUTPUT_DIR = "./qwen-braingraph-lora6"
MAX_SEQ_LENGTH = 32768

# ==========================================
# 3. Data Preparation
# ==========================================
def load_edgelist_dataset(data_dir):
    files = glob.glob(os.path.join(data_dir, "*.txt"))
    if not files:
        raise ValueError(f"No .txt files found in {data_dir}.")

    dataset_samples = []
    for file_path in files[:500]:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()

        prompt = (
            "Below is a structural human brain connectome graph of 400 nodes represented as a comma-separated edge list.\n\n"
            "### Edge List:\n"
            f"{content}<|endoftext|>"
        )
        dataset_samples.append({"text": prompt})

    return Dataset.from_list(dataset_samples)

accelerator.print("Loading dataset...")
dataset = load_edgelist_dataset(DATA_DIR)

# Split into train/validation
dataset = dataset.train_test_split(test_size=0.05, seed=42)
accelerator.print(f"Loaded {len(dataset['train'])} training samples and {len(dataset['test'])} validation samples.")

# ==========================================
# 4. Model & Tokenizer Initialization
# ==========================================
accelerator.print("Loading tokenizer and model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token

# 4-bit Quantization configuration to fit the 30B model on standard GPUs
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map={"": accelerator.local_process_index},
    trust_remote_code=True
)

model.config.use_cache = False
model = prepare_model_for_kbit_training(model)
model.gradient_checkpointing_enable()

# ==========================================
# 5. LoRA Configuration
# ==========================================
# Targeting the attention and MLP layers of the Qwen architecture
peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

# ==========================================
# 6. Training Arguments & SFTTrainer
# ==========================================
training_args = SFTConfig(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    logging_steps=10,
    max_steps=500,
    save_strategy="steps",
    save_steps=100,
    eval_strategy="no",
    # eval_steps=100,
    optim="paged_adamw_32bit",
    fp16=False,
    bf16=True,
    max_grad_norm=0.3,
    warmup_ratio=0.03,

    dataset_text_field="text",
    max_length=MAX_SEQ_LENGTH,

    # Accelerate speedups
    torch_compile=True,                  # JIT-compile the model for faster forward/backward passes
    dataloader_num_workers=4,            # Parallel data loading
    dataloader_pin_memory=True,          # Faster host-to-device transfers
    ddp_find_unused_parameters=False,    # Faster DDP (all params are used in LoRA)
    gradient_checkpointing_kwargs={"use_reentrant": False},  # Non-reentrant checkpointing (works with torch.compile)
)

trainer = SFTTrainer(
    model=model,
    train_dataset=dataset['train'],
    eval_dataset=dataset['test'],
    peft_config=peft_config,
    processing_class=tokenizer,
    args=training_args,
)

# ==========================================
# 7. Execute Training
# ==========================================
accelerator.print("Starting fine-tuning...")
trainer.train()

# Save the final adapter (only on main process)
if accelerator.is_main_process:
    print("Saving fine-tuned LoRA adapter...")
    trainer.model.save_pretrained(os.path.join(OUTPUT_DIR, "final_adapter"))
    tokenizer.save_pretrained(os.path.join(OUTPUT_DIR, "final_adapter"))
    print("Done!")

accelerator.wait_for_everyone()
