import os
import glob
import json
import shutil
import random
from collections import OrderedDict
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
DATA_DIR = os.environ.get("DATA_DIR", "../../data/edgelists/HCPAge")
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "../../models_finetuned/qwen-braingraph-age")

MAX_SEQ_LEN = int(os.environ.get("MAX_SEQ_LEN", "200000"))
TRAIN_NUM_GRAPHS = int(os.environ.get("TRAIN_NUM_GRAPHS", "0"))  # 0 means use all files
NUM_EPOCHS = int(os.environ.get("NUM_EPOCHS", "3"))
RANDOM_SEED = int(os.environ.get("RANDOM_SEED", "42"))
VAL_RATIO = float(os.environ.get("VAL_RATIO", "0.05"))

PER_DEVICE_BATCH_SIZE = int(os.environ.get("PER_DEVICE_BATCH_SIZE", "1"))
GRAD_ACCUM_STEPS = int(os.environ.get("GRAD_ACCUM_STEPS", "4"))
LEARNING_RATE = float(os.environ.get("LEARNING_RATE", "1e-4"))
LOGGING_STEPS = int(os.environ.get("LOGGING_STEPS", "10"))
SAVE_STEPS = int(os.environ.get("SAVE_STEPS", "100"))  # 0 disables intermediate checkpoints
EVAL_STEPS = int(os.environ.get("EVAL_STEPS", str(SAVE_STEPS if SAVE_STEPS > 0 else LOGGING_STEPS)))

CP_SIZE = int(os.environ.get("CP_SIZE", "4"))
DP_SHARD_SIZE = int(os.environ.get("DP_SHARD_SIZE", "2"))

# Shuffle source-row order in TRAINING SET only, once during preprocessing
SHUFFLE_SOURCE_ROWS = os.environ.get("SHUFFLE_SOURCE_ROWS", "1") == "1"

if PER_DEVICE_BATCH_SIZE != 1:
    raise ValueError("This script assumes PER_DEVICE_BATCH_SIZE=1.")

if not (0.0 < VAL_RATIO < 1.0):
    raise ValueError(f"VAL_RATIO must be in (0, 1), got {VAL_RATIO}.")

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
    "It is represented as a comma-separated edge list.\n\n"
    "### Graph:\n"
)

# ==========================================
# 2. Helpers
# ==========================================
def shuffle_edge_rows_preserve_half_graph(content: str, rng: random.Random) -> str:
    """
    Shuffle source-row blocks in an edge-list file while preserving:
    - optional header line: source,target
    - each edge as source,target
    - only edges with target > source
    - within-row order of targets
    """
    lines = [line.strip() for line in content.splitlines() if line.strip()]
    if not lines:
        return content

    header = None
    start_idx = 0
    if lines[0].lower() == "source,target":
        header = lines[0]
        start_idx = 1

    row_dict = OrderedDict()

    for line in lines[start_idx:]:
        parts = line.split(",")
        if len(parts) != 2:
            continue

        s_str, t_str = parts[0].strip(), parts[1].strip()

        try:
            s = int(s_str)
            t = int(t_str)
        except ValueError:
            continue

        if t <= s:
            continue

        if s not in row_dict:
            row_dict[s] = []
        row_dict[s].append(f"{s},{t}")

    row_blocks = list(row_dict.values())
    rng.shuffle(row_blocks)

    out_lines = []
    if header is not None:
        out_lines.append(header)

    for block in row_blocks:
        out_lines.extend(block)

    return "\n".join(out_lines) + "\n"


def load_graph_dataset(data_dir, limit=None):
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
                "graph_text": content,
                "source_file": os.path.basename(file_path),
            }
        )

    return Dataset.from_list(samples)


def split_train_val_dataset(dataset: Dataset, val_ratio: float, seed: int):
    if len(dataset) < 2:
        raise ValueError("Need at least 2 samples to create both train and validation splits.")

    val_count = max(1, int(round(len(dataset) * val_ratio)))
    val_count = min(val_count, len(dataset) - 1)

    split = dataset.train_test_split(
        test_size=val_count,
        seed=seed,
        shuffle=True,
    )
    return split["train"], split["test"]


def maybe_shuffle_train_rows(example, idx):
    if not SHUFFLE_SOURCE_ROWS:
        return example

    rng = random.Random(RANDOM_SEED + idx)
    shuffled_text = shuffle_edge_rows_preserve_half_graph(example["graph_text"], rng)

    return {
        "prompt_text": example["prompt_text"],
        "graph_text": shuffled_text,
        "source_file": example["source_file"],
    }


def tokenize_function(batch, tokenizer, max_seq_len, eos_token):
    prompt_enc = tokenizer(
        batch["prompt_text"],
        add_special_tokens=False,
        return_attention_mask=False,
        return_token_type_ids=False,
    )

    content_with_eos = [text + eos_token for text in batch["graph_text"]]
    content_enc = tokenizer(
        content_with_eos,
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


def compute_eval_loss(model, batch, accelerator, use_cp):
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

    return loss, local_loss_sum, local_token_count


def train_one_batch(model, batch, accelerator, optimizer, scheduler, use_cp):
    """
    Important: backward happens inside the same CP context as the forward pass.
    """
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

    return loss.detach(), local_loss_sum.detach(), local_token_count.detach()


@torch.no_grad()
def evaluate_validation_loss(model, val_dataloader, accelerator, use_cp):
    model.eval()

    total_loss_sum = torch.zeros(1, device=accelerator.device, dtype=torch.float64)
    total_token_count = torch.zeros(1, device=accelerator.device, dtype=torch.float64)

    for batch in val_dataloader:
        loss, local_loss_sum, local_token_count = compute_eval_loss(model, batch, accelerator, use_cp)
        del loss
        total_loss_sum += local_loss_sum.detach().to(torch.float64)
        total_token_count += local_token_count.detach().to(torch.float64)

    gathered_loss_sum = accelerator.gather(total_loss_sum)
    gathered_token_count = accelerator.gather(total_token_count)

    val_loss = (gathered_loss_sum.sum() / gathered_token_count.sum().clamp_min(1.0)).item()
    model.train()
    return val_loss


def write_best_info(output_dir, info_dict):
    tmp_path = os.path.join(output_dir, "best_checkpoint_info.json")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(info_dict, f, indent=2, sort_keys=True)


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
    transformer_cls_names_to_wrap=["Qwen3_5MoeDecoderLayer"],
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
    print(f"MODEL_ID={MODEL_ID}")
    print(f"MAX_SEQ_LEN={MAX_SEQ_LEN}")
    print(f"TRAIN_NUM_GRAPHS={'ALL' if TRAIN_NUM_GRAPHS <= 0 else TRAIN_NUM_GRAPHS}")
    print(f"NUM_EPOCHS={NUM_EPOCHS}")
    print(f"GRAD_ACCUM_STEPS={GRAD_ACCUM_STEPS}")
    print(f"VAL_RATIO={VAL_RATIO}")
    print(f"SAVE_STEPS={SAVE_STEPS}")
    print(f"EVAL_STEPS={EVAL_STEPS}")
    print(f"SHUFFLE_SOURCE_ROWS={SHUFFLE_SOURCE_ROWS}")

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
raw_dataset = load_graph_dataset(DATA_DIR, limit=limit)

if len(raw_dataset) == 0:
    raise ValueError("Dataset is empty after loading files.")

train_raw_dataset, val_raw_dataset = split_train_val_dataset(
    raw_dataset,
    val_ratio=VAL_RATIO,
    seed=RANDOM_SEED,
)

with accelerator.main_process_first():
    if SHUFFLE_SOURCE_ROWS:
        train_raw_dataset = train_raw_dataset.map(
            maybe_shuffle_train_rows,
            with_indices=True,
            load_from_cache_file=False,
            desc="Shuffling source rows in training dataset",
        )

if accelerator.is_main_process:
    print(f"Loaded {len(raw_dataset)} total samples")
    print(f"Train samples: {len(train_raw_dataset)} | Validation samples: {len(val_raw_dataset)}")

with accelerator.main_process_first():
    train_dataset = train_raw_dataset.map(
        lambda batch: tokenize_function(batch, tokenizer, MAX_SEQ_LEN, tokenizer.eos_token),
        batched=True,
        remove_columns=train_raw_dataset.column_names,
        load_from_cache_file=True,
        desc="Tokenizing train dataset",
    )
    val_dataset = val_raw_dataset.map(
        lambda batch: tokenize_function(batch, tokenizer, MAX_SEQ_LEN, tokenizer.eos_token),
        batched=True,
        remove_columns=val_raw_dataset.column_names,
        load_from_cache_file=True,
        desc="Tokenizing validation dataset",
    )

if accelerator.is_main_process:
    max_train_seen = max(len(x) for x in train_dataset["input_ids"])
    max_val_seen = max(len(x) for x in val_dataset["input_ids"])
    max_prompt_len = max(int(x) for x in train_dataset["prompt_len"])
    print(f"Max tokenized length in train dataset: {max_train_seen}")
    print(f"Max tokenized length in val dataset:   {max_val_seen}")
    print(f"Prompt prefix token length:           {max_prompt_len}")
    if max(max_train_seen, max_val_seen) >= MAX_SEQ_LEN:
        print("Warning: at least one sample hit MAX_SEQ_LEN and may be truncated.")

train_dataloader = torch.utils.data.DataLoader(
    train_dataset,
    batch_size=PER_DEVICE_BATCH_SIZE,
    shuffle=True,
    collate_fn=lambda features: collate_fn(features, tokenizer, CP_SIZE, MAX_SEQ_LEN),
)

val_dataloader = torch.utils.data.DataLoader(
    val_dataset,
    batch_size=PER_DEVICE_BATCH_SIZE,
    shuffle=False,
    collate_fn=lambda features: collate_fn(features, tokenizer, CP_SIZE, MAX_SEQ_LEN),
)

# ==========================================
# 5. Model config
# ==========================================
if accelerator.is_main_process:
    print("Initializing config...")

config = AutoConfig.from_pretrained(MODEL_ID, trust_remote_code=True)

if accelerator.is_main_process:
    text_cfg = getattr(config, "text_config", config)
    print("Loaded model config without custom YaRN overrides.")
    print(f"text max_position_embeddings: {getattr(text_cfg, 'max_position_embeddings', 'n/a')}")
    print(f"has rope_parameters: {getattr(text_cfg, 'rope_parameters', None) is not None}")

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
        "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj",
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
model, optimizer, train_dataloader, val_dataloader = accelerator.prepare(
    model, optimizer, train_dataloader, val_dataloader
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
# 10. Train loop with context parallelism + validation
# ==========================================
if accelerator.is_main_process:
    print("Starting training...")

update_step = 0
model.train()
use_cp = CP_SIZE > 1 and hasattr(accelerator, "maybe_context_parallel")

best_val_loss = float("inf")
best_step = None
best_epoch = None
best_source = None

try:
    for epoch in range(NUM_EPOCHS):
        for step, batch in enumerate(train_dataloader):
            with accelerator.accumulate(model):
                loss, local_loss_sum, local_token_count = train_one_batch(
                    model=model,
                    batch=batch,
                    accelerator=accelerator,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    use_cp=use_cp,
                )

            if accelerator.sync_gradients:
                current_step = update_step
                should_log = (current_step % LOGGING_STEPS == 0)
                should_save = (SAVE_STEPS > 0 and current_step > 0 and current_step % SAVE_STEPS == 0)
                should_eval = (EVAL_STEPS > 0 and current_step > 0 and current_step % EVAL_STEPS == 0)

                if should_log:
                    gathered_loss_sum = accelerator.gather(local_loss_sum.reshape(1))
                    gathered_token_count = accelerator.gather(
                        local_token_count.to(local_loss_sum.dtype).reshape(1)
                    )

                    if accelerator.is_main_process:
                        logged_loss = (
                            gathered_loss_sum.sum()
                            / gathered_token_count.sum().clamp_min(1.0)
                        ).item()
                        print(f"epoch={epoch} update_step={current_step} train_loss={logged_loss:.6f}")

                if should_save:
                    ckpt_dir = os.path.join(OUTPUT_DIR, f"checkpoint-{current_step}")
                    save_adapter_checkpoint(accelerator, model, tokenizer, ckpt_dir)

                if should_eval:
                    val_loss = evaluate_validation_loss(model, val_dataloader, accelerator, use_cp)

                    if accelerator.is_main_process:
                        print(f"epoch={epoch} update_step={current_step} val_loss={val_loss:.6f}")

                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        best_step = current_step
                        best_epoch = epoch
                        best_source = f"step_{current_step}"
                        best_dir = os.path.join(OUTPUT_DIR, "best_adapter")
                        save_adapter_checkpoint(accelerator, model, tokenizer, best_dir)
                        if accelerator.is_main_process:
                            write_best_info(
                                OUTPUT_DIR,
                                {
                                    "best_epoch": best_epoch,
                                    "best_step": best_step,
                                    "best_val_loss": best_val_loss,
                                    "best_source": best_source,
                                },
                            )

                update_step += 1

        val_loss = evaluate_validation_loss(model, val_dataloader, accelerator, use_cp)
        if accelerator.is_main_process:
            print(f"epoch={epoch} end_of_epoch_val_loss={val_loss:.6f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_step = update_step - 1 if update_step > 0 else 0
            best_epoch = epoch
            best_source = f"epoch_{epoch}_end"
            best_dir = os.path.join(OUTPUT_DIR, "best_adapter")
            save_adapter_checkpoint(accelerator, model, tokenizer, best_dir)
            if accelerator.is_main_process:
                write_best_info(
                    OUTPUT_DIR,
                    {
                        "best_epoch": best_epoch,
                        "best_step": best_step,
                        "best_val_loss": best_val_loss,
                        "best_source": best_source,
                    },
                )

    if best_step is None:
        final_val_loss = evaluate_validation_loss(model, val_dataloader, accelerator, use_cp)
        best_val_loss = final_val_loss
        best_step = max(0, update_step - 1)
        best_epoch = NUM_EPOCHS - 1
        best_source = "final_state"
        best_dir = os.path.join(OUTPUT_DIR, "best_adapter")
        save_adapter_checkpoint(accelerator, model, tokenizer, best_dir)
        if accelerator.is_main_process:
            write_best_info(
                OUTPUT_DIR,
                {
                    "best_epoch": best_epoch,
                    "best_step": best_step,
                    "best_val_loss": best_val_loss,
                    "best_source": best_source,
                },
            )

    accelerator.wait_for_everyone()

    if accelerator.is_main_process:
        best_dir = os.path.join(OUTPUT_DIR, "best_adapter")
        final_dir = os.path.join(OUTPUT_DIR, "final_adapter")
        if os.path.exists(final_dir):
            shutil.rmtree(final_dir)
        shutil.copytree(best_dir, final_dir)
        write_best_info(
            OUTPUT_DIR,
            {
                "best_epoch": best_epoch,
                "best_step": best_step,
                "best_val_loss": best_val_loss,
                "best_source": best_source,
                "final_adapter_source": "best_adapter",
            },
        )
        print(f"Copied best adapter to {final_dir}")

    accelerator.wait_for_everyone()

finally:
    try:
        accelerator.end_training()
    except Exception:
        pass