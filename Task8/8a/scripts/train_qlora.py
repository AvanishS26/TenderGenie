
import json
import time
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training
)


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "models" / "qlora_model"
RESULTS_DIR = BASE_DIR / "results"

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

EPOCHS = 3
BATCH_SIZE = 2
GRADIENT_ACCUMULATION = 4
LEARNING_RATE = 2e-4
MAX_LENGTH = 512

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU is not available.")

device = torch.device("cuda")
print("GPU:", torch.cuda.get_device_name(0))


# --------------------------------------------------
# 2. Load tokenizer
# --------------------------------------------------

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token


# --------------------------------------------------
# 3. Dataset with answer-only labels
# --------------------------------------------------

class TenderDataset(Dataset):

    def __init__(self, file_path):
        self.examples = []

        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.examples.append(json.loads(line))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):

        example = self.examples[index]

        system_message = (
            "You are a tender information extraction assistant. "
            "Answer using only the provided tender text. "
            "Be accurate and concise. Do not invent information."
        )

        user_message = (
            f"Question: {example['instruction']}\n\n"
            f"Tender text:\n{example['input']}"
        )

        prompt_messages = [
            {"role": "system", "content": system_message},
            {"role": "user", "content": user_message}
        ]

        full_messages = prompt_messages + [
            {"role": "assistant", "content": example["output"]}
        ]

        prompt_ids = tokenizer.apply_chat_template(
            prompt_messages,
            tokenize=True,
            add_generation_prompt=True
        )

        full_ids = tokenizer.apply_chat_template(
            full_messages,
            tokenize=True,
            add_generation_prompt=False
        )

        if hasattr(prompt_ids, "input_ids"):
            prompt_ids = prompt_ids.input_ids

        if hasattr(full_ids, "input_ids"):
            full_ids = full_ids.input_ids

        if isinstance(prompt_ids, torch.Tensor):
            prompt_ids = prompt_ids.tolist()

        if isinstance(full_ids, torch.Tensor):
            full_ids = full_ids.tolist()

        if prompt_ids and isinstance(prompt_ids[0], list):
            prompt_ids = prompt_ids[0]

        if full_ids and isinstance(full_ids[0], list):
            full_ids = full_ids[0]

        prompt_ids = list(prompt_ids)
        full_ids = list(full_ids)

        # Truncate while preserving the answer.
        if len(full_ids) > MAX_LENGTH:

            excess = len(full_ids) - MAX_LENGTH

            if excess >= len(prompt_ids):
                raise ValueError(
                    "Prompt is too long; cannot preserve the answer."
                )

            prompt_ids = prompt_ids[:-excess]
            full_ids = full_ids[:MAX_LENGTH]

        labels = full_ids.copy()

        # Ignore system and user prompt tokens.
        prompt_length = min(len(prompt_ids), len(labels))
        labels[:prompt_length] = [-100] * prompt_length

        return {
            "input_ids": full_ids,
            "attention_mask": [1] * len(full_ids),
            "labels": labels
        }


def collate_batch(batch):

    max_len = max(len(item["input_ids"]) for item in batch)

    input_ids = []
    attention_masks = []
    labels = []

    for item in batch:

        pad_len = max_len - len(item["input_ids"])

        input_ids.append(
            item["input_ids"] +
            [tokenizer.pad_token_id] * pad_len
        )

        attention_masks.append(
            item["attention_mask"] + [0] * pad_len
        )

        labels.append(
            item["labels"] + [-100] * pad_len
        )

    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(
            attention_masks, dtype=torch.long
        ),
        "labels": torch.tensor(labels, dtype=torch.long)
    }


train_dataset = TenderDataset(DATA_DIR / "train.jsonl")
validation_dataset = TenderDataset(DATA_DIR / "validation.jsonl")

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_batch
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=collate_batch
)

print("Training examples:", len(train_dataset))
print("Validation examples:", len(validation_dataset))


# --------------------------------------------------
# 4. Load base model in 4-bit precision
# --------------------------------------------------

print("\nLoading 4-bit quantized base model...")

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",
    use_kernels=False
)

model.config.use_cache = False
model.config.pad_token_id = tokenizer.pad_token_id

model = prepare_model_for_kbit_training(
    model,
    use_gradient_checkpointing=False
)


# --------------------------------------------------
# 5. Apply LoRA
# --------------------------------------------------

lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=["q_proj", "v_proj"],
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

trainable_params = sum(
    p.numel() for p in model.parameters() if p.requires_grad
)

total_params = sum(
    p.numel() for p in model.parameters()
)

print("Trainable parameters:", trainable_params)
print("Total parameters:", total_params)


# --------------------------------------------------
# 6. Training setup
# --------------------------------------------------

optimizer = torch.optim.AdamW(
    [p for p in model.parameters() if p.requires_grad],
    lr=LEARNING_RATE
)

scaler = torch.amp.GradScaler("cuda")

torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()

step_times = []
training_losses = []

print("\nStarting QLoRA training...")


# --------------------------------------------------
# 7. Training loop
# --------------------------------------------------

for epoch in range(EPOCHS):

    model.train()

    epoch_loss_sum = 0.0
    epoch_tokens = 0

    optimizer.zero_grad()

    number_batches = len(train_loader)

    for batch_index, batch in enumerate(train_loader):

        # Start timing before the first forward pass
        # of each gradient accumulation group.
        is_group_start = (
            batch_index % GRADIENT_ACCUMULATION == 0
        )

        if is_group_start:
            torch.cuda.synchronize()
            step_start_time = time.perf_counter()

        batch = {
            key: value.to(device)
            for key, value in batch.items()
        }

        # Count actual answer tokens.
        answer_tokens = (
            batch["labels"] != -100
        ).sum().item()

        if answer_tokens == 0:
            raise ValueError("Batch contains no answer tokens.")

        # Forward pass.
        outputs = model(**batch)

        loss = outputs.loss

        epoch_loss_sum += loss.item() * answer_tokens
        epoch_tokens += answer_tokens

        # Determine actual accumulation group size.
        group_start = (
            batch_index // GRADIENT_ACCUMULATION
        ) * GRADIENT_ACCUMULATION

        group_size = min(
            GRADIENT_ACCUMULATION,
            number_batches - group_start
        )

        # Backward pass.
        scaler.scale(loss / group_size).backward()

        is_update_step = (
            (batch_index + 1) % GRADIENT_ACCUMULATION == 0
            or batch_index + 1 == number_batches
        )

        if is_update_step:

            # Optimizer update.
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

            # Wait for GPU operations to finish before
            # stopping the timer.
            torch.cuda.synchronize()

            step_time = time.perf_counter() - step_start_time
            step_times.append(step_time)

    average_loss = epoch_loss_sum / epoch_tokens
    training_losses.append(average_loss)

    print(
        f"Epoch {epoch + 1}/{EPOCHS} "
        f"| Training Loss: {average_loss:.4f}"
    )


# --------------------------------------------------
# 8. Validation loss
# --------------------------------------------------

print("\nCalculating validation loss...")

model.eval()

validation_loss_sum = 0.0
validation_tokens = 0

with torch.no_grad():

    for batch in validation_loader:

        batch = {
            key: value.to(device)
            for key, value in batch.items()
        }

        outputs = model(**batch)

        answer_tokens = (
            batch["labels"] != -100
        ).sum().item()

        validation_loss_sum += (
            outputs.loss.item() * answer_tokens
        )

        validation_tokens += answer_tokens

validation_loss = validation_loss_sum / validation_tokens


# --------------------------------------------------
# 9. Collect metrics
# --------------------------------------------------

peak_memory_gb = (
    torch.cuda.max_memory_allocated() / (1024 ** 3)
)

average_step_time = (
    sum(step_times) / len(step_times)
    if step_times else 0
)

total_training_time = sum(step_times)

print("\n========== QLoRA RESULTS ==========")

print("Trainable parameters:", trainable_params)
print("Total parameters:", total_params)
print(f"Peak GPU memory: {peak_memory_gb:.3f} GB")
print(
    f"Average training step time: "
    f"{average_step_time:.4f} seconds"
)
print(
    f"Total measured training time: "
    f"{total_training_time:.2f} seconds"
)
print("Number of training steps:", len(step_times))
print(f"Final training loss: {training_losses[-1]:.4f}")
print(f"Validation loss: {validation_loss:.4f}")


# --------------------------------------------------
# 10. Save model and results
# --------------------------------------------------

model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

results = {
    "method": "QLoRA",
    "trainable_parameters": trainable_params,
    "total_parameters": total_params,
    "peak_gpu_memory_gb": peak_memory_gb,
    "average_training_step_time_seconds": average_step_time,
    "total_measured_training_time_seconds": total_training_time,
    "number_of_training_steps": len(step_times),
    "step_times_seconds": step_times,
    "training_losses": training_losses,
    "validation_loss": validation_loss,
    "epochs": EPOCHS,
    "batch_size": BATCH_SIZE,
    "gradient_accumulation": GRADIENT_ACCUMULATION,
    "learning_rate": LEARNING_RATE,
    "training_examples": len(train_dataset),
    "validation_examples": len(validation_dataset),
    "loss_type": "assistant_answer_only"
}

with open(
    RESULTS_DIR / "qlora_results.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(results, f, indent=4)

print("\nQLoRA adapter saved to:", OUTPUT_DIR)
print("Results saved to:", RESULTS_DIR / "qlora_results.json")
