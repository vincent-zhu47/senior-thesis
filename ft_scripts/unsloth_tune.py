import os
import glob
import torch
from datasets import Dataset

from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from unsloth import FastLanguageModel

from trl import SFTTrainer, SFTConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

# ==========================================
# 1. Configuration
# ==========================================
MODEL_ID = "Qwen/Qwen3-30B-A3B-Base"
DATA_DIR = "training_data/HCPTask"
OUTPUT_DIR = "./qwen-braingraph-3-task-unsloth"
MAX_SEQ_LENGTH = 32768

# ==========================================
# 2. Data Preparation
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

print("Loading dataset...")
dataset = load_edgelist_dataset(DATA_DIR)

# Split into train/validation
dataset = dataset.train_test_split(test_size=0.05, seed=42)
print(f"Loaded {len(dataset['train'])} training samples and {len(dataset['test'])} validation samples.")

# ==========================================
# 3. Model & Tokenizer Initialization
# ==========================================
print("Loading tokenizer and model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token

# 4-bit Quantization configuration to fit the 30B model on standard GPUs
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = MODEL_ID,
    max_seq_length = MAX_SEQ_LENGTH,
    dtype = None, # Auto-detects bf16
    load_in_4bit = True,
)

model = FastLanguageModel.get_peft_model(
    model,
    r = 16,
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_alpha = 32,
    lora_dropout = 0, # Unsloth optimizes dropout = 0 specifically
    bias = "none",
    use_gradient_checkpointing = "unsloth", # 30% faster gradient checkpointing
    random_state = 42,
)

model.config.use_cache = False
model = prepare_model_for_kbit_training(model)
model.gradient_checkpointing_enable()

# ==========================================
# 4. LoRA Configuration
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
# 5. Training Arguments & SFTTrainer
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
# 6. Execute Training
# ==========================================
print("Starting fine-tuning...")
trainer.train()

# Save the final adapter
print("Saving fine-tuned LoRA adapter...")
trainer.model.save_pretrained(os.path.join(OUTPUT_DIR, "final_adapter"))
tokenizer.save_pretrained(os.path.join(OUTPUT_DIR, "final_adapter"))
print("Done!")