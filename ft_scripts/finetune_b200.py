import os
import glob
from contextlib import nullcontext

import torch
import torch.nn.functional as F

from datasets import Dataset
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    get_cosine_schedule_with_warmup,
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
)
from accelerate import Accelerator
from accelerate.parallelism_config import ParallelismConfig
from accelerate.utils import FullyShardedDataParallelPlugin

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# ==========================================
# 1. Configuration
# ==========================================
MODEL_ID = os.environ.get("MODEL_ID", "Qwen/Qwen3.5-35B-A3B-Base")
DATA_DIR = os.environ.get("DATA_DIR", "training_data/HCPTask")
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "qwen-braingraph-35-task")

MAX_SEQ_LEN = int(os.environ.get("MAX_SEQ_LEN", "32768"))
TRAIN_NUM_GRAPHS = int(os.environ.get("TRAIN_NUM_GRAPHS", "1000"))  # 0 means use all files
NUM_EPOCHS = int(os.environ.get("NUM_EPOCHS", "3"))
RANDOM_SEED = int(os.environ.get("RANDOM_SEED", "42"))

YARN_FACTOR = float(os.environ.get("YARN_FACTOR", "4.0"))

PER_DEVICE_BATCH_SIZE = int(os.environ.get("PER_DEVICE_BATCH_SIZE", "1"))
GRAD_ACCUM_STEPS = int(os.environ.get("GRAD_ACCUM_STEPS", "4"))
LEARNING_RATE = float(os.environ.get("LEARNING_RATE", "1e-4"))
LOGGING_STEPS = int(os.environ.get("LOGGING_STEPS", "10"))
SAVE_STEPS = int(os.environ.get("SAVE_STEPS", "25"))  # 0 disables intermediate checkpoints

# Keep defaults matching the configuration that ran cleanly.
# Override from launcher as needed.
CP_SIZE = int(os.environ.get("CP_SIZE", "2"))
DP_SHARD_SIZE = int(os.environ.get("DP_SHARD_SIZE", "2"))

if PER_DEVICE_BATCH_SIZE != 1:
    raise ValueError("This script assumes PER_DEVICE_BATCH_SIZE=1.")

if CP_SIZE > 1 and MAX_SEQ_LEN % (CP_SIZE * 2) != 0:
    raise ValueError(
        f"MAX_SEQ_LEN={MAX_SEQ_LEN} must be divisible by CP_SIZE * 2 = {CP_SIZE * 2} "
        "for context parallelism."
    )

torch.manual_seed(RANDOM_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)

PROMPT_PREFIX = (
    "Below is a human brain connectome graph with 1000 nodes labeled 1 to 1000. "
    "Each line represents one node and lists only neighbors with greater indices. "
    "The format is: NODE <id> DEGREE <k> : [neighbors] ENDROW. "
    "Consecutive neighbors may be compressed as ranges using start-end notation.\n\n"
    "### Graph:\n"
)

# ==========================================
# 2. Helpers
# ==========================================
def load_graph_dataset(data_dir, eos_token, limit=None):
    files = sorted(glob.glob(os.path.join(data_dir, "*.txt")))
    if not files:
        raise ValueError(f"No .txt files found in {data_dir}.")

    if limit is not None:
        files = files[:limit]

    samples = []
    for file_path in files:
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()

        samples.append(
            {
                "prompt_text": PROMPT_PREFIX,
                "content_text": f"{content}{eos_token}",
                "source_file": os.path.basename(file_path),
            }
        )

    return Dataset.from_list(samples)


def tokenize_function(batch, tokenizer, max_seq_len):
    prompt_enc = tokenizer(
        batch["prompt_text"],
        add_special_tokens=False,
        return_attention_mask=False,
        return_token_type_ids=False,
    )
    content_enc = tokenizer(
        batch["content_text"],
        add_special_tokens=False,
        return_attention_mask=False,
        return_token_type_ids=False,
    )

    input_ids = []
    prompt_lens = []

    for prompt_ids, content_ids in zip(prompt_enc["input_ids"], content_enc["input_ids"]):
        ids = prompt_ids + content_ids

        if len(ids) > max_seq_len:
            ids = ids[:max_seq_len]

        input_ids.append(ids)
        prompt_lens.append(min(len(prompt_ids), len(ids)))

    return {
        "input_ids": input_ids,
        "prompt_len": prompt_lens,
    }


def collate_fn(features, tokenizer, cp_size, max_seq_len):
    if len(features) != 1:
        raise ValueError("collate_fn expects exactly one sample per device.")

    f = features[0]
    ids = f["input_ids"]
    prompt_len = int(f["prompt_len"])

    multiple = cp_size * 2 if cp_size > 1 else 1
    padded_len = ((len(ids) + multiple - 1) // multiple) * multiple

    if padded_len > max_seq_len:
        raise ValueError(
            f"Padded length {padded_len} exceeds MAX_SEQ_LEN={max_seq_len}. "
            "Use a MAX_SEQ_LEN divisible by CP_SIZE*2."
        )

    pad_len = padded_len - len(ids)
    input_ids = ids + [tokenizer.pad_token_id] * pad_len

    effective_prompt_len = min(prompt_len, len(ids))
    targets = (
        [-100] * effective_prompt_len
        + ids[effective_prompt_len:]
        + [-100] * pad_len
    )

    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long).unsqueeze(0),
        "targets": torch.tensor(targets, dtype=torch.long).unsqueeze(0),
        "prompt_len": torch.tensor(effective_prompt_len, dtype=torch.long),
    }


def save_adapter_checkpoint(accelerator, model, tokenizer, save_dir):
    accelerator.wait_for_everyone()

    state_dict = accelerator.get_state_dict(model)
    unwrapped = accelerator.unwrap_model(model)

    unwrapped.save_pretrained(
        save_dir,
        is_main_process=accelerator.is_main_process,
        save_function=accelerator.save,
        state_dict=state_dict,
        safe_serialization=True,
    )

    if accelerator.is_main_process:
        tokenizer.save_pretrained(save_dir)
        print(f"Saved to {save_dir}")

    accelerator.wait_for_everyone()


# ==========================================
# 3. Parallelism setup
# ==========================================
parallelism_config = ParallelismConfig(
    cp_size=CP_SIZE,
    dp_shard_size=DP_SHARD_SIZE,
    tp_size=1,
    dp_replicate_size=1,
)

fsdp_plugin = FullyShardedDataParallelPlugin(
    fsdp_version=2,
    auto_wrap_policy="transformer_based_wrap",
    transformer_cls_names_to_wrap=["Qwen3MoeDecoderLayer"],
    state_dict_type="SHARDED_STATE_DICT",
    cpu_ram_efficient_loading=False,
    activation_checkpointing=True,
    reshard_after_forward=True,
    forward_prefetch=None,
)

accelerator = Accelerator(
    mixed_precision="bf16",
    gradient_accumulation_steps=GRAD_ACCUM_STEPS,
    parallelism_config=parallelism_config,
    fsdp_plugin=fsdp_plugin,
)

world_size = accelerator.num_processes
expected_world_size = CP_SIZE * DP_SHARD_SIZE
if world_size != expected_world_size:
    raise ValueError(
        f"world_size={world_size}, but CP_SIZE * DP_SHARD_SIZE = "
        f"{CP_SIZE} * {DP_SHARD_SIZE} = {expected_world_size}. "
        "Set launcher --num_processes and topology to match."
    )

if accelerator.is_main_process:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("===== PARALLELISM =====")
    print(f"world_size:         {world_size}")
    print(f"cp_size:            {CP_SIZE}")
    print(f"dp_shard_size:      {DP_SHARD_SIZE}")
    print("=======================")
    print(f"MAX_SEQ_LEN={MAX_SEQ_LEN}")
    print(f"TRAIN_NUM_GRAPHS={'ALL' if TRAIN_NUM_GRAPHS <= 0 else TRAIN_NUM_GRAPHS}")
    print(f"NUM_EPOCHS={NUM_EPOCHS}")
    print(f"GRAD_ACCUM_STEPS={GRAD_ACCUM_STEPS}")

# ==========================================
# 4. Tokenizer + dataset
# ==========================================
if accelerator.is_main_process:
    print("Loading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

tokenizer.padding_side = "right"

if accelerator.is_main_process:
    print(f"Tokenizer EOS token: {repr(tokenizer.eos_token)}")
    print(f"Tokenizer PAD token: {repr(tokenizer.pad_token)}")
    print("Loading dataset...")

limit = None if TRAIN_NUM_GRAPHS <= 0 else TRAIN_NUM_GRAPHS
raw_dataset = load_graph_dataset(DATA_DIR, tokenizer.eos_token, limit=limit)

if len(raw_dataset) == 0:
    raise ValueError("Dataset is empty after loading files.")

if accelerator.is_main_process:
    print(f"Loaded {len(raw_dataset)} samples")

with accelerator.main_process_first():
    train_dataset = raw_dataset.map(
        lambda batch: tokenize_function(batch, tokenizer, MAX_SEQ_LEN),
        batched=True,
        remove_columns=raw_dataset.column_names,
        num_proc=1,
        load_from_cache_file=False,
    )

if accelerator.is_main_process:
    max_seen = max(len(x) for x in train_dataset["input_ids"])
    max_prompt_len = max(int(x) for x in train_dataset["prompt_len"])
    print(f"Max tokenized length in dataset: {max_seen}")
    print(f"Prompt prefix token length:      {max_prompt_len}")
    if max_seen >= MAX_SEQ_LEN:
        print("Warning: at least one sample hit MAX_SEQ_LEN and may be truncated.")

train_dataloader = torch.utils.data.DataLoader(
    train_dataset,
    batch_size=PER_DEVICE_BATCH_SIZE,
    shuffle=True,
    collate_fn=lambda features: collate_fn(features, tokenizer, CP_SIZE, MAX_SEQ_LEN),
)

# ==========================================
# 5. Model config + YaRN
# ==========================================
if accelerator.is_main_process:
    print("Initializing config...")

config = AutoConfig.from_pretrained(MODEL_ID, trust_remote_code=True)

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

if accelerator.is_main_process:
    print(f"Original max_position_embeddings: {orig_ctx}")
    print("Applied rope_scaling:", config.rope_scaling)
    print("New max_position_embeddings:", config.max_position_embeddings)

# ==========================================
# 6. QLoRA model load
# ==========================================
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_quant_storage=torch.bfloat16,
)

if accelerator.is_main_process:
    print("Loading model...")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    config=config,
    quantization_config=bnb_config,
    torch_dtype=torch.bfloat16,
    trust_remote_code=True,
    attn_implementation="sdpa",
)

model.config.use_cache = False
model.config.pad_token_id = tokenizer.pad_token_id

if hasattr(model, "generation_config") and model.generation_config is not None:
    model.generation_config.pad_token_id = tokenizer.pad_token_id

# Keep model-level gradient checkpointing OFF.
# Use only FSDP activation checkpointing.
model = prepare_model_for_kbit_training(
    model,
    use_gradient_checkpointing=False,
)

if accelerator.is_main_process:
    print("activation_checkpointing:", fsdp_plugin.activation_checkpointing)
    print("is_gradient_checkpointing:", getattr(model, "is_gradient_checkpointing", "missing"))

# ==========================================
# 7. LoRA
# ==========================================
peft_config = LoraConfig(
    r=32,
    lora_alpha=64,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    lora_dropout=0.02,
    bias="none",
    task_type="CAUSAL_LM",
)

model = get_peft_model(model, peft_config)

if accelerator.is_main_process and hasattr(model, "print_trainable_parameters"):
    model.print_trainable_parameters()

# ==========================================
# 8. Optimizer
# ==========================================
trainable_params = [p for p in model.parameters() if p.requires_grad]

optimizer = torch.optim.AdamW(
    trainable_params,
    lr=LEARNING_RATE,
)

# ==========================================
# 9. Prepare with Accelerator
# ==========================================
model, optimizer, train_dataloader = accelerator.prepare(
    model, optimizer, train_dataloader
)

steps_per_epoch = max(1, len(train_dataloader))
num_update_steps_per_epoch = max(
    1,
    (steps_per_epoch + GRAD_ACCUM_STEPS - 1) // GRAD_ACCUM_STEPS,
)
num_training_steps = max(1, num_update_steps_per_epoch * NUM_EPOCHS)

scheduler = get_cosine_schedule_with_warmup(
    optimizer,
    num_warmup_steps=min(100, max(1, num_training_steps // 50)),
    num_training_steps=num_training_steps,
)

scheduler = accelerator.prepare(scheduler)

optimizer.zero_grad(set_to_none=True)

if accelerator.is_main_process:
    print(f"steps_per_epoch={steps_per_epoch}")
    print(f"num_update_steps_per_epoch={num_update_steps_per_epoch}")
    print(f"num_training_steps={num_training_steps}")

# ==========================================
# 10. Train loop with context parallelism
# ==========================================
if accelerator.is_main_process:
    print("Starting training...")

update_step = 0
model.train()

use_cp = CP_SIZE > 1 and hasattr(accelerator, "maybe_context_parallel")

try:
    for epoch in range(NUM_EPOCHS):
        for step, batch in enumerate(train_dataloader):
            with accelerator.accumulate(model):
                cp_buffers = [batch["input_ids"], batch["targets"]]

                cp_ctx = (
                    accelerator.maybe_context_parallel(
                        buffers=cp_buffers,
                        buffer_seq_dims=[1, 1],
                        no_restore_buffers=set(cp_buffers),
                    )
                    if use_cp
                    else nullcontext()
                )

                with cp_ctx:
                    outputs = model(
                        input_ids=batch["input_ids"],
                        use_cache=False,
                    )
                    logits = outputs.logits

                    shift_logits = logits[:, :-1, :].contiguous()
                    shift_targets = batch["targets"][:, 1:].contiguous()

                    local_loss_sum = F.cross_entropy(
                        shift_logits.view(-1, shift_logits.size(-1)),
                        shift_targets.view(-1),
                        ignore_index=-100,
                        reduction="sum",
                    )
                    local_token_count = shift_targets.ne(-100).sum().clamp_min(1)
                    loss = local_loss_sum / local_token_count.to(local_loss_sum.dtype)

                    accelerator.backward(loss)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

            if accelerator.sync_gradients:
                should_log = (update_step % LOGGING_STEPS == 0)
                should_save = (SAVE_STEPS > 0 and update_step > 0 and update_step % SAVE_STEPS == 0)

                if should_log:
                    gathered_loss_sum = accelerator.gather(local_loss_sum.detach().reshape(1))
                    gathered_token_count = accelerator.gather(
                        local_token_count.detach().to(local_loss_sum.dtype).reshape(1)
                    )

                    if accelerator.is_main_process:
                        logged_loss = (
                            gathered_loss_sum.sum()
                            / gathered_token_count.sum().clamp_min(1.0)
                        ).item()
                        print(f"epoch={epoch} update_step={update_step} loss={logged_loss:.6f}")

                if should_save:
                    ckpt_dir = os.path.join(OUTPUT_DIR, f"checkpoint-{update_step}")
                    save_adapter_checkpoint(accelerator, model, tokenizer, ckpt_dir)

                update_step += 1

    final_dir = os.path.join(OUTPUT_DIR, "final_adapter")
    save_adapter_checkpoint(accelerator, model, tokenizer, final_dir)

finally:
    try:
        accelerator.end_training()
    except Exception:
        pass