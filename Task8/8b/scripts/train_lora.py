
import json
import time
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model


# 1. Configuration

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "models" / "lora_model"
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


# 2. Load tokenizer

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token


# 3. Dataset with answer-only labels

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

        messages = self.examples[index]["messages"]

        prompt_messages = messages[:-1]
        full_messages = messages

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

        # Separate prompt and assistant answer tokens.
        answer_ids = full_ids[len(prompt_ids):]

        if not answer_ids:
            raise ValueError(
                f"Example {index} contains no assistant answer tokens."
            )

        # Preserve the complete answer if the prompt is too long.
        if len(full_ids) > MAX_LENGTH:

            if len(answer_ids) >= MAX_LENGTH:
                raise ValueError(
                    f"Answer in example {index} exceeds MAX_LENGTH."
                )

            prompt_budget = MAX_LENGTH - len(answer_ids)
            prompt_ids = prompt_ids[-prompt_budget:]

            full_ids = prompt_ids + answer_ids

        prompt_length = len(prompt_ids)

        labels = full_ids.copy()

        # Ignore prompt tokens during loss calculation.
        labels[:prompt_length] = [-100] * prompt_length

        return {
            "input_ids": full_ids,
            "attention_mask": [1] * len(full_ids),
            "labels": labels
        }


# 4. Batch padding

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
        "attention_mask": torch.tensor(attention_masks, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long)
    }


# 5. Load datasets

train_dataset = TenderDataset(
    DATA_DIR / "train_formatted.jsonl"
)

validation_dataset = TenderDataset(
    DATA_DIR / "validation_formatted.jsonl"
)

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


# 6. Load base model

print("\nLoading base model...")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16,
    device_map="auto",
    use_kernels=False
)

model.config.use_cache = False
model.config.pad_token_id = tokenizer.pad_token_id


# 7. Apply LoRA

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


# 8. Training setup

optimizer = torch.optim.AdamW(
    [p for p in model.parameters() if p.requires_grad],
    lr=LEARNING_RATE
)

scaler = torch.amp.GradScaler("cuda")

torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()

step_times = []
training_losses = []

print("\nStarting Task 8b LoRA training...")


# 9. Training loop

for epoch in range(EPOCHS):

    model.train()

    epoch_loss_sum = 0.0
    epoch_tokens = 0

    optimizer.zero_grad()

    number_batches = len(train_loader)

    for batch_index, batch in enumerate(train_loader):

        batch = {
            key: value.to(device)
            for key, value in batch.items()
        }

        answer_tokens = (
            batch["labels"] != -100
        ).sum().item()

        if answer_tokens == 0:
            raise ValueError("Batch contains no answer tokens.")

        outputs = model(**batch)

        loss = outputs.loss

        epoch_loss_sum += loss.item() * answer_tokens
        epoch_tokens += answer_tokens

        group_start = (
            batch_index // GRADIENT_ACCUMULATION
        ) * GRADIENT_ACCUMULATION

        group_size = min(
            GRADIENT_ACCUMULATION,
            number_batches - group_start
        )

        scaler.scale(loss / group_size).backward()

        is_update_step = (
            (batch_index + 1) % GRADIENT_ACCUMULATION == 0
            or batch_index + 1 == number_batches
        )

        if is_update_step:

            torch.cuda.synchronize()
            start_time = time.perf_counter()

            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

            torch.cuda.synchronize()

            step_times.append(
                time.perf_counter() - start_time
            )

    average_loss = epoch_loss_sum / epoch_tokens
    training_losses.append(average_loss)

    print(
        f"Epoch {epoch + 1}/{EPOCHS} "
        f"| Training Loss: {average_loss:.4f}"
    )


# 10. Validation loss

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


# 11. Collect metrics

peak_memory_gb = (
    torch.cuda.max_memory_allocated() / (1024 ** 3)
)

average_step_time = (
    sum(step_times) / len(step_times)
    if step_times else 0
)

print("\n========== TASK 8B LoRA RESULTS ==========")

print("Trainable parameters:", trainable_params)
print("Total parameters:", total_params)
print(f"Peak GPU memory: {peak_memory_gb:.3f} GB")
print(
    f"Average optimizer step time: "
    f"{average_step_time:.4f} seconds"
)
print(f"Final training loss: {training_losses[-1]:.4f}")
print(f"Validation loss: {validation_loss:.4f}")


# 12. Save adapter and results

model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

results = {
    "method": "LoRA",
    "trainable_parameters": trainable_params,
    "total_parameters": total_params,
    "peak_gpu_memory_gb": peak_memory_gb,
    "average_optimizer_step_time_seconds": average_step_time,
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
    RESULTS_DIR / "lora_results.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(results, f, indent=4)

print("\nLoRA adapter saved to:", OUTPUT_DIR)
print("Results saved to:", RESULTS_DIR / "lora_results.json")
    