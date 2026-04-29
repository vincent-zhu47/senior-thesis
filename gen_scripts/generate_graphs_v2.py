import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# ==========================================
# 1. Configuration Paths
# ==========================================
BASE_MODEL_ID = "Qwen/Qwen3-30B-A3B-Base"
ADAPTER_DIR = "./qwen-braingraph-lora5/final_adapter"
OUTPUT_DIR = "./124graphs_2"
TOTAL_GRAPHS = 100

# ==========================================
# 2. Load Base Model in bfloat16
# ==========================================
print("Loading base model...")
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_ID,
    dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True
)

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# ==========================================
# 3. Attach Fine-Tuned LoRA Adapters
# ==========================================
print("Attaching LoRA adapters...")
model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)
model.eval()

# ==========================================
# 4. Generate Graphs (Edge Lists)
# ==========================================
prompt = (
    "Below is a structural human brain connectome graph of 124 nodes represented as a comma-separated edge list.\n\n"
    "### Edge List:\n"
)

inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"\nStarting batch generation of {TOTAL_GRAPHS} graphs...")

for i in range(59, TOTAL_GRAPHS + 1):
    print(f"Generating graph {i} of {TOTAL_GRAPHS}...")

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=32768,
            top_p=0.95,
            temperature=0.7,
            do_sample=True,
            repetition_penalty=1.1
        )

    response = tokenizer.decode(outputs[0], skip_special_tokens=True)

    output_filename = os.path.join(OUTPUT_DIR, f"graph{i}.txt")
    with open(output_filename, "w", encoding="utf-8") as file:
        file.write(response)

print(f"\nSuccess! All {TOTAL_GRAPHS} graphs have been saved to {OUTPUT_DIR}.")
