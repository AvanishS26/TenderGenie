
import json
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

INPUT_FILE = DATA_DIR / "examples.jsonl"

# Tender-wise split
TRAIN_TENDERS = [f"Gem{i}" for i in range(1, 7)]
VAL_TENDERS = ["Gem7", "Gem8"]
TEST_TENDERS = ["Gem9", "Gem10"]

# Read all examples
examples = []

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    for line in file:
        if line.strip():
            examples.append(json.loads(line))

# Split examples based on tender_id
train_data = []
val_data = []
test_data = []

for example in examples:
    tender_id = example["tender_id"]

    if tender_id in TRAIN_TENDERS:
        train_data.append(example)

    elif tender_id in VAL_TENDERS:
        val_data.append(example)

    elif tender_id in TEST_TENDERS:
        test_data.append(example)

    else:
        raise ValueError(f"Unknown tender ID: {tender_id}")


# Save each split
def save_jsonl(data, filename):
    output_path = DATA_DIR / filename

    with open(output_path, "w", encoding="utf-8") as file:
        for item in data:
            file.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"Saved {len(data)} examples to {output_path.name}")


save_jsonl(train_data, "train.jsonl")
save_jsonl(val_data, "validation.jsonl")
save_jsonl(test_data, "test.jsonl")


# Display summary
print("\nDataset split summary")
print("---------------------")
print("Total examples:", len(examples))
print("Training:", len(train_data))
print("Validation:", len(val_data))
print("Testing:", len(test_data))

print("\nTraining tenders:", TRAIN_TENDERS)
print("Validation tenders:", VAL_TENDERS)
print("Testing tenders:", TEST_TENDERS)


# Verify no tender leakage
assert set(TRAIN_TENDERS).isdisjoint(VAL_TENDERS)
assert set(TRAIN_TENDERS).isdisjoint(TEST_TENDERS)
assert set(VAL_TENDERS).isdisjoint(TEST_TENDERS)

assert len(examples) == (
    len(train_data) + len(val_data) + len(test_data)
)

print("\nAll split checks passed!")
