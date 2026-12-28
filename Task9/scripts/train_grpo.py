import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from trl import GRPOTrainer, GRPOConfig

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Task9.scripts.grpo_reward_functions import (
    reward_valid_json,
    reward_no_repetition,
    reward_fields_correct
)


# --------------------------------------------------
# 1. Paths and model configuration
# --------------------------------------------------

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

LORA_PATH = "Task8/8b/models/lora_model"

TRAIN_DATA = "Task9/data/grpo_train.jsonl"

OUTPUT_DIR = "Task9/models/grpo_adapter"


# --------------------------------------------------
# 2. Check GPU
# --------------------------------------------------

if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU is not available.")

print("GPU:", torch.cuda.get_device_name(0))


# --------------------------------------------------
# 3. Load tokenizer
# --------------------------------------------------

print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(LORA_PATH)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

tokenizer.padding_side = "left"


# --------------------------------------------------
# 4. Load base model
# --------------------------------------------------

print("\nLoading base model...")

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    dtype=torch.float16,
    device_map="auto",
    use_kernels=False
)


# --------------------------------------------------
# 5. Load existing LoRA adapter as trainable
# --------------------------------------------------

print("\nLoading Task 8b LoRA adapter...")

model = PeftModel.from_pretrained(
    base_model,
    LORA_PATH,
    is_trainable=True
)

model.print_trainable_parameters()


# --------------------------------------------------
# 6. Load GRPO training dataset
# --------------------------------------------------

print("\nLoading GRPO dataset...")

dataset = load_dataset(
    "json",
    data_files=TRAIN_DATA,
    split="train"
)

print("Training records:", len(dataset))
print("Dataset columns:", dataset.column_names)


# --------------------------------------------------
# 7. Define GRPO configuration
# --------------------------------------------------

training_args = GRPOConfig(
    output_dir=OUTPUT_DIR,

    per_device_train_batch_size=2,
    gradient_accumulation_steps=2,

    num_generations=2,
    max_completion_length=160,

    max_steps=10,
    learning_rate=1e-5,

    fp16=True,
    gradient_checkpointing=True,

    beta=0.0,

    logging_steps=1,
    save_steps=10,
    save_total_limit=1,

    report_to="none",
    remove_unused_columns=False
)


# --------------------------------------------------
# 8. Create GRPO trainer
# --------------------------------------------------

print("\nCreating GRPO trainer...")

trainer = GRPOTrainer(
    model=model,

    reward_funcs=[
        reward_valid_json,
        reward_no_repetition,
        reward_fields_correct
    ],

    args=training_args,

    train_dataset=dataset,

    processing_class=tokenizer
)


# --------------------------------------------------
# 9. Start training
# --------------------------------------------------

print("\nStarting GRPO training...")

trainer.train()


# --------------------------------------------------
# 10. Save trained adapter
# --------------------------------------------------

print("\nSaving GRPO adapter...")

trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print("\nGRPO training completed.")
print("Saved model:", OUTPUT_DIR)
