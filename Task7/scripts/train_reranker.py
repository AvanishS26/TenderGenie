
import json
from pathlib import Path

from sentence_transformers import CrossEncoder, InputExample
from torch.utils.data import DataLoader


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

TRAIN_FILE = BASE_DIR / "data" / "train_pairs.jsonl"
MODEL_DIR = BASE_DIR / "models" / "fine_tuned_reranker_token350"

BASE_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

EPOCHS = 3
BATCH_SIZE = 8
LEARNING_RATE = 2e-5
MAX_LENGTH = 512


# --------------------------------------------------
# 2. Load training examples
# --------------------------------------------------

train_examples = []

with open(TRAIN_FILE, "r", encoding="utf-8") as file:
    for line in file:
        if line.strip():
            item = json.loads(line)

            train_examples.append(
                InputExample(
                    texts=item["text"],
                    label=float(item["label"])
                )
            )

print(f"Loaded {len(train_examples)} training pairs.")


# --------------------------------------------------
# 3. Load pretrained cross-encoder
# --------------------------------------------------

print("\nLoading pretrained cross-encoder...")

model = CrossEncoder(
    BASE_MODEL,
    num_labels=1,
    max_length=MAX_LENGTH,
    device="cpu"
)

print("Model loaded.")


# --------------------------------------------------
# 4. Create training DataLoader
# --------------------------------------------------

train_dataloader = DataLoader(
    train_examples,
    shuffle=True,
    batch_size=BATCH_SIZE
)


# --------------------------------------------------
# 5. Fine-tune the model
# --------------------------------------------------

print("\nStarting fine-tuning...")

model.fit(
    train_dataloader=train_dataloader,
    epochs=EPOCHS,
    optimizer_params={
        "lr": LEARNING_RATE
    },
    warmup_steps=0,
    show_progress_bar=True
)

# Explicitly create the output directory and save the model.
MODEL_DIR.mkdir(parents=True, exist_ok=True)
model.save(str(MODEL_DIR))

print(f"Model saved successfully to: {MODEL_DIR}")


# --------------------------------------------------
# 6. Save model
# --------------------------------------------------

print("\nFine-tuning completed.")
print(f"Model saved to: {MODEL_DIR}")
