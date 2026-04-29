import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

# ==========================================
# 1. Configuration Paths
# ==========================================
# The original model you fine-tuned
BASE_MODEL_ID = "Qwen/Qwen3-30B-A3B-Base"

# The folder where your finetuning.py script saved the final weights
ADAPTER_DIR = "./finetuned_models/qwen-braingraph-lora5/final_adapter" # Update this to your actual output directory

# ==========================================
# 2. Load Base Model in 4-bit (To save VRAM)
# ==========================================
print("Loading base model...")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16
)

# Using device_map="auto" works perfectly here because inference uses vastly less memory than training
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True
)

# base_model = AutoModelForCausalLM.from_pretrained(
#     BASE_MODEL_ID,
#     torch_dtype=torch.bfloat16,
#     device_map="auto",
#     trust_remote_code=True
# )

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, trust_remote_code=True)

# ==========================================
# 3. Attach Your Fine-Tuned Adapters
# ==========================================
print("Attaching LoRA adapters...")
model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)
model.eval() # Set the model to evaluation mode

# ==========================================
# 4. Generate the Graph (Edge List)
# ==========================================
# Craft your prompt exactly how it looked during your training data setup
prompt = (
    "Below is a structural human brain connectome graph of 124 nodes represented as a comma-separated edge list.\n\n"
    "### Edge List:\n"
)

print("\nGenerating graph...")
inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

total_graphs = 100
print(f"\nStarting batch generation of {total_graphs} graphs...")

for i in range(100, total_graphs + 1):
    print(f"Generating graph {i} of {total_graphs}...")

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=32768, # How long the generated edge list can be
            top_p=0.95,       
            temperature=0.98,          # Keep it low for structural data (less hallucinations)
            do_sample=True,
            repetition_penalty=1.1    # Prevents infinite loops like "NodeA -> NodeB, NodeA -> NodeB"
        )

    # Decode and print the result
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # ==========================================
    # 5. Save the Output to a File
    # ==========================================
    output_filename = f"./generated_graphs/124graphs_3/graph{i}.txt"

    # Open the file in write mode ("w") and save the text
    with open(output_filename, "w", encoding="utf-8") as file:
        file.write(response)

print(f"\n✅ Success! All {total_graphs} graphs have been saved to your directory.")