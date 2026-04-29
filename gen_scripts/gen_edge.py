import os
import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import PeftModel

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# ==========================================
# 1. Configuration
# ==========================================
BASE_MODEL_ID = os.environ.get("BASE_MODEL_ID", "Qwen/Qwen3.5-35B-A3B-Base")

# Point this to the Qwen 3.5 adapter you actually trained.
ADAPTER_DIR = os.environ.get(
    "ADAPTER_DIR",
    "./qwen-braingraph-35-edge/final_adapter",
)

OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "./generated_graphs/35edge")

TOTAL_GRAPHS = int(os.environ.get("TOTAL_GRAPHS", "10"))

# Keep this at 1 by default for very long generations.
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "1"))

# Must match training.
MAX_SEQ_LEN = int(os.environ.get("MAX_SEQ_LEN", "200000"))

TEMPERATURE = float(os.environ.get("TEMPERATURE", "0.7"))
TOP_P = float(os.environ.get("TOP_P", "0.95"))
REPETITION_PENALTY = float(os.environ.get("REPETITION_PENALTY", "1.1"))

HF_TOKEN = os.environ.get("HF_TOKEN")
LOCAL_FILES_ONLY = os.environ.get("LOCAL_FILES_ONLY", "0") == "1"

PROMPT = (
    "Below is a human brain connectome graph with 1000 nodes labeled 1 to 1000. "
    "It is represented as a comma-separated edge list.\n\n"
    "### Graph:\n"
)

# ==========================================
# 2. Tokenizer
# ==========================================
print("Loading tokenizer from adapter dir...")
tokenizer = AutoTokenizer.from_pretrained(
    ADAPTER_DIR,
    trust_remote_code=True,
    token=HF_TOKEN,
    local_files_only=LOCAL_FILES_ONLY,
)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

tokenizer.padding_side = "left"

# ==========================================
# 3. Load base config (no YaRN override for Qwen 3.5)
# ==========================================
print("Loading base config...")
config = AutoConfig.from_pretrained(
    BASE_MODEL_ID,
    trust_remote_code=True,
    token=HF_TOKEN,
    local_files_only=LOCAL_FILES_ONLY,
)

text_cfg = getattr(config, "text_config", config)
print(f"text max_position_embeddings: {getattr(text_cfg, 'max_position_embeddings', 'n/a')}")
print(f"has rope_parameters: {getattr(text_cfg, 'rope_parameters', None) is not None}")

# ==========================================
# 4. Load quantized base model
# ==========================================
print("Loading base model...")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_quant_storage=torch.bfloat16,
)

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_ID,
    config=config,
    quantization_config=bnb_config,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
    attn_implementation="sdpa",
    token=HF_TOKEN,
    local_files_only=LOCAL_FILES_ONLY,
)

# Resize embeddings in case the adapter tokenizer added custom tokens
if len(tokenizer) != base_model.get_input_embeddings().num_embeddings:
    print(
        f"Resizing embeddings: "
        f"{base_model.get_input_embeddings().num_embeddings} -> {len(tokenizer)}"
    )
    base_model.resize_token_embeddings(len(tokenizer))

base_model.config.pad_token_id = tokenizer.pad_token_id
base_model.config.eos_token_id = tokenizer.eos_token_id
base_model.config.use_cache = True

# ==========================================
# 5. Attach LoRA adapters
# ==========================================
print("Attaching LoRA adapters...")
model = PeftModel.from_pretrained(
    base_model,
    ADAPTER_DIR,
    token=HF_TOKEN,
    local_files_only=LOCAL_FILES_ONLY,
)
model.eval()

if hasattr(model, "generation_config") and model.generation_config is not None:
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    model.generation_config.eos_token_id = tokenizer.eos_token_id

# ==========================================
# 6. Prepare prompt
# ==========================================
model_device = next(model.parameters()).device

inputs = tokenizer(
    PROMPT,
    return_tensors="pt",
    add_special_tokens=False,
)

inputs = {k: v.to(model_device) for k, v in inputs.items()}
input_length = inputs["input_ids"].shape[1]

if input_length >= MAX_SEQ_LEN:
    raise ValueError(
        f"Prompt alone is too long: {input_length} tokens, "
        f"which exceeds MAX_SEQ_LEN={MAX_SEQ_LEN}."
    )

max_possible_new_tokens = MAX_SEQ_LEN - input_length
requested_max_new_tokens = int(
    os.environ.get("MAX_NEW_TOKENS", str(max_possible_new_tokens))
)
max_new_tokens = min(requested_max_new_tokens, max_possible_new_tokens)

print(f"Prompt tokens:         {input_length}")
print(f"Max possible new toks: {max_possible_new_tokens}")
print(f"Using max_new_tokens:  {max_new_tokens}")
print(f"BATCH_SIZE:            {BATCH_SIZE}")

# ==========================================
# 7. Generate
# ==========================================
os.makedirs(OUTPUT_DIR, exist_ok=True)

graph_idx = 1
print(f"Generating {TOTAL_GRAPHS} graphs...")

while graph_idx <= TOTAL_GRAPHS:
    batch = min(BATCH_SIZE, TOTAL_GRAPHS - graph_idx + 1)
    print(f"Generating graphs {graph_idx}-{graph_idx + batch - 1}...")

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            num_return_sequences=batch,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            repetition_penalty=REPETITION_PENALTY,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            use_cache=True,
        )

    for output in outputs:
        response = tokenizer.decode(
            output[input_length:],
            skip_special_tokens=True,
        )

        out_path = os.path.join(OUTPUT_DIR, f"graph{graph_idx}.txt")
        with open(out_path, "w", encoding="utf-8", newline="") as f:
            f.write(response)

        graph_idx += 1

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

print(f"\nDone. {TOTAL_GRAPHS} graphs saved to {OUTPUT_DIR}/")