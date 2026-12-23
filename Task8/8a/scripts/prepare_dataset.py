
import json
from pathlib import Path
from collections import Counter

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

INPUT_FILE = DATA_DIR / "all_examples.jsonl"
TRAIN_FILE = DATA_DIR / "train.jsonl"
VALIDATION_FILE = DATA_DIR / "validation.jsonl"

# Tender-level split to prevent data leakage
TRAIN_TENDERS = {
    "Gem1", "Gem2", "Gem3", "Gem4",
    "Gem5", "Gem6", "Gem7", "Gem8"
}

VALIDATION_TENDERS = {"Gem9", "Gem10"}

# Load all examples
examples = []

with open(INPUT_FILE, "r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            examples.append(json.loads(line))

# Split examples
train_data = [
    item for item in examples
    if item["tender_id"] in TRAIN_TENDERS
]

validation_data = [
    item for item in examples
    if item["tender_id"] in VALIDATION_TENDERS
]

# Check that every tender belongs to the expected split
unknown_tenders = {
    item["tender_id"] for item in examples
} - TRAIN_TENDERS - VALIDATION_TENDERS

if unknown_tenders:
    raise ValueError(f"Unexpected tender IDs: {unknown_tenders}")

# Check total count
if len(train_data) + len(validation_data) != len(examples):
    raise ValueError("Some examples were not assigned to a split.")

# Save JSONL files
def save_jsonl(data, file_path):
    with open(file_path, "w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

save_jsonl(train_data, TRAIN_FILE)
save_jsonl(validation_data, VALIDATION_FILE)

# Display results
print("Dataset preparation completed!")
print("Total examples:", len(examples))
print("Training examples:", len(train_data))
print("Validation examples:", len(validation_data))

print("\nTraining distribution:")
for tender, count in sorted(
    Counter(x["tender_id"] for x in train_data).items()
):
    print(f"{tender}: {count}")

print("\nValidation distribution:")
for tender, count in sorted(
    Counter(x["tender_id"] for x in validation_data).items()
):
    print(f"{tender}: {count}")
