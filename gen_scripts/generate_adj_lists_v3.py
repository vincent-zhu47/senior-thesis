import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig, BitsAndBytesConfig
from peft import PeftModel

# ==========================================
# 1. Configuration
# ==========================================
BASE_MODEL_ID = "Qwen/Qwen3-30B-A3B-Base"
ADAPTER_DIR = "/nfs/roberts/project/pi_ql324/vz47/cpsc4900/qwen-braingraph-lora-full-b200/final_adapter"
OUTPUT_DIR = "/nfs/roberts/project/pi_ql324/vz47/cpsc4900/generated_graphs/gen_2"
TOTAL_GRAPHS = 18

MAX_SEQ_LEN = 110000
YARN_FACTOR = 4.0

# ==========================================
# 2. Load Tokenizer
# ==========================================
print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# ==========================================
# 3. Load Base Model with YaRN + 4-bit
# ==========================================
print("Initializing config with YaRN RoPE scaling...")
config = AutoConfig.from_pretrained(BASE_MODEL_ID, trust_remote_code=True)

orig_ctx = getattr(config, "max_position_embeddings", None)
if orig_ctx is None:
    raise ValueError("Could not find config.max_position_embeddings.")

rope_theta = getattr(config, "rope_theta", 1000000.0)
config.rope_theta = float(rope_theta)
config.max_position_embeddings = MAX_SEQ_LEN

config.rope_scaling = {
    "rope_type": "yarn",
    "factor": float(YARN_FACTOR),
    "original_max_position_embeddings": int(orig_ctx),
    "rope_theta": float(rope_theta),
}

print(f"Original max_position_embeddings: {orig_ctx}")
print(f"New max_position_embeddings: {config.max_position_embeddings}")
print(f"YaRN scaling factor: {YARN_FACTOR}")

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)

print("Loading base model...")
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_ID,
    config=config,
    quantization_config=bnb_config,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
    attn_implementation="sdpa",
)

# ==========================================
# 4. Attach LoRA Adapters
# ==========================================
print("Attaching LoRA adapters...")
model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)
model.eval()

# ==========================================
# 5. Prepare Prompt (matches training format)
# ==========================================
prompt = (
    "Below is a human brain connectome graph with 1000 nodes labeled 1 to 1000. "
    "It is represented as a dictionary mapping each node to a list of neighbors with greater indices. "
    "Consecutive neighbors may be compressed as ranges using start-end notation.\n\n"
    "### Graph:\n"
)

inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==========================================
# 6. Generate Graphs
# ==========================================
print(f"\nStarting generation of {TOTAL_GRAPHS} graphs...")

for i in range(1, TOTAL_GRAPHS + 1):
    print(f"Generating graph {i} of {TOTAL_GRAPHS}...")

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_SEQ_LEN,
            top_p=0.95,
            temperature=0.7,
            do_sample=True,
            repetition_penalty=1.1,
        )

    response = tokenizer.decode(outputs[0], skip_special_tokens=True)

    output_filename = os.path.join(OUTPUT_DIR, f"graph_{i:05d}.txt")
    with open(output_filename, "w", encoding="utf-8") as f:
        f.write(response)

    print(f"  Saved to {output_filename}")

print(f"\nDone! {TOTAL_GRAPHS} graphs saved to {OUTPUT_DIR}/")
