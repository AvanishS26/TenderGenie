
import json
import csv
from pathlib import Path
from collections import Counter


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

CHUNKS_FILE = BASE_DIR / "data" / "chunks.jsonl"
QUESTIONS_FILE = BASE_DIR / "data" / "questions.csv"
MAPPING_FILE = BASE_DIR / "data" / "positive_chunk_mapping.csv"
NEGATIVES_FILE = BASE_DIR / "data" / "hard_negatives.jsonl"

OUTPUT_FILE = BASE_DIR / "data" / "train_pairs.jsonl"

TRAIN_TENDERS = {
    "Gem1", "Gem2", "Gem3", "Gem4",
    "Gem5", "Gem6", "Gem7"
}


# --------------------------------------------------
# 2. Load chunks
# --------------------------------------------------

chunks = {}

with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
    for line in file:
        if line.strip():
            chunk = json.loads(line)
            chunks[chunk["chunk_id"]] = chunk

print(f"Loaded {len(chunks)} chunks.")


# --------------------------------------------------
# 3. Load training questions
# --------------------------------------------------

questions = {}

with open(QUESTIONS_FILE, "r", encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)

    for row in reader:
        if row["tender_id"] in TRAIN_TENDERS:
            questions[row["question_id"]] = row

print(f"Loaded {len(questions)} training questions.")


# --------------------------------------------------
# 4. Load positive mappings
# --------------------------------------------------

positive_mapping = {}

with open(MAPPING_FILE, "r", encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)

    for row in reader:

        if row["tender_id"] not in TRAIN_TENDERS:
            continue

        question_id = row["question_id"]

        if question_id in positive_mapping:
            raise ValueError(
                f"Duplicate mapping for {question_id}"
            )

        positive_ids = [
            chunk_id.strip()
            for chunk_id in row["positive_chunk_ids"].split(";")
            if chunk_id.strip()
        ]

        if not positive_ids:
            raise ValueError(
                f"No positive chunks mapped for {question_id}"
            )

        positive_mapping[question_id] = positive_ids

print(f"Loaded {len(positive_mapping)} training positive mappings.")


# --------------------------------------------------
# 5. Load hard negatives
# --------------------------------------------------

negatives = []

with open(NEGATIVES_FILE, "r", encoding="utf-8") as file:
    for line in file:
        if line.strip():
            negatives.append(json.loads(line))

print(f"Loaded {len(negatives)} hard-negative records.")


# --------------------------------------------------
# 6. Validate question and mapping consistency
# --------------------------------------------------

if set(questions) != set(positive_mapping):
    missing = set(questions) - set(positive_mapping)
    extra = set(positive_mapping) - set(questions)

    raise ValueError(
        f"Question/mapping mismatch. Missing: {missing}, Extra: {extra}"
    )

for question_id, question in questions.items():

    for chunk_id in positive_mapping[question_id]:

        if chunk_id not in chunks:
            raise ValueError(
                f"Missing positive chunk: {chunk_id}"
            )

        if chunks[chunk_id]["tender_id"] != question["tender_id"]:
            raise ValueError(
                f"Tender mismatch for {question_id}: {chunk_id}"
            )


# --------------------------------------------------
# 7. Prepare positive and negative pairs
# --------------------------------------------------

training_pairs = []

negative_lookup = {}

for item in negatives:
    negative_lookup.setdefault(
        item["question_id"], []
    ).append(item)


for question_id, question in questions.items():

    tender_id = question["tender_id"]
    question_text = question["question"]

    positive_ids = set(positive_mapping[question_id])

    # Add every positive chunk as a separate positive pair.
    for positive_chunk_id in sorted(positive_ids):

        positive_chunk = chunks[positive_chunk_id]

        training_pairs.append({
            "question_id": question_id,
            "tender_id": tender_id,
            "chunk_id": positive_chunk_id,
            "text": [question_text, positive_chunk["text"]],
            "label": 1,
            "pair_type": "positive"
        })

    # Add hard negatives.
    question_negatives = negative_lookup.get(question_id, [])

    seen_negative_ids = set()

    for item in question_negatives:

        negative_chunk_id = item["negative_chunk_id"]

        # No positive chunk may be labelled negative.
        if negative_chunk_id in positive_ids:
            raise ValueError(
                f"Positive chunk found among negatives for "
                f"{question_id}: {negative_chunk_id}"
            )

        if negative_chunk_id in seen_negative_ids:
            raise ValueError(
                f"Duplicate negative for {question_id}: "
                f"{negative_chunk_id}"
            )

        if negative_chunk_id not in chunks:
            raise ValueError(
                f"Missing negative chunk: {negative_chunk_id}"
            )

        negative_chunk = chunks[negative_chunk_id]

        if negative_chunk["tender_id"] != tender_id:
            raise ValueError(
                f"Cross-tender negative for {question_id}: "
                f"{negative_chunk_id}"
            )

        if negative_chunk["tender_id"] not in TRAIN_TENDERS:
            raise ValueError(
                f"Test tender found in negatives: {negative_chunk_id}"
            )

        seen_negative_ids.add(negative_chunk_id)

        training_pairs.append({
            "question_id": question_id,
            "tender_id": tender_id,
            "chunk_id": negative_chunk_id,
            "text": [question_text, negative_chunk["text"]],
            "label": 0,
            "pair_type": "negative"
        })

    print(
        f"{question_id}: "
        f"{len(positive_ids)} positives, "
        f"{len(seen_negative_ids)} negatives"
    )


# --------------------------------------------------
# 8. Validate final dataset
# --------------------------------------------------

label_counts = Counter(
    pair["label"] for pair in training_pairs
)

positive_count = label_counts[1]
negative_count = label_counts[0]

expected_positive_count = sum(
    len(ids) for ids in positive_mapping.values()
)

if len(questions) != 21:
    raise ValueError(
        f"Expected 21 training questions, found {len(questions)}"
    )

if positive_count != expected_positive_count:
    raise ValueError(
        f"Expected {expected_positive_count} positive pairs, "
        f"found {positive_count}"
    )

if negative_count != len(negatives):
    raise ValueError(
        "Some negative records were not included or were duplicated."
    )

if any(
    len(pair["text"]) != 2
    or not all(
        isinstance(value, str) and value.strip()
        for value in pair["text"]
    )
    for pair in training_pairs
):
    raise ValueError("Invalid question-chunk text pair found.")


# --------------------------------------------------
# 9. Save training dataset
# --------------------------------------------------

with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
    for pair in training_pairs:
        file.write(
            json.dumps(pair, ensure_ascii=False) + "\n"
        )


# --------------------------------------------------
# 10. Print summary
# --------------------------------------------------

print("\n" + "=" * 50)
print("TRAINING DATASET PREPARATION COMPLETE")
print("=" * 50)

print(f"Training questions : {len(questions)}")
print(f"Positive pairs     : {positive_count}")
print(f"Negative pairs     : {negative_count}")
print(f"Total pairs        : {len(training_pairs)}")

print(f"\nSaved to: {OUTPUT_FILE}")
