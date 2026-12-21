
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
NEGATIVES_FILE = BASE_DIR / "data" / "hard_negatives.jsonl"

OUTPUT_FILE = BASE_DIR / "data" / "train_pairs.jsonl"

TRAIN_TENDERS = {
    "Gem1", "Gem2", "Gem3", "Gem4",
    "Gem5", "Gem6", "Gem7"
}


# --------------------------------------------------
# 2. Load chunks and create lookup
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

questions = []

with open(QUESTIONS_FILE, "r", encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)

    for row in reader:
        if row["tender_id"] in TRAIN_TENDERS:
            questions.append(row)

print(f"Loaded {len(questions)} training questions.")


# --------------------------------------------------
# 4. Load hard negatives
# --------------------------------------------------

negatives = []

with open(NEGATIVES_FILE, "r", encoding="utf-8") as file:
    for line in file:
        if line.strip():
            negatives.append(json.loads(line))

print(f"Loaded {len(negatives)} hard-negative records.")


# --------------------------------------------------
# 5. Prepare positive and negative pairs
# --------------------------------------------------

training_pairs = []

negative_lookup = {}

for item in negatives:
    negative_lookup.setdefault(item["question_id"], []).append(item)


for question in questions:

    question_id = question["question_id"]
    tender_id = question["tender_id"]
    question_text = question["question"]
    positive_chunk_id = question["positive_chunk_id"]

    # Check positive chunk.
    if positive_chunk_id not in chunks:
        raise ValueError(
            f"Missing positive chunk: {positive_chunk_id}"
        )

    positive_chunk = chunks[positive_chunk_id]

    if positive_chunk["tender_id"] != tender_id:
        raise ValueError(
            f"Tender mismatch for {question_id}"
        )

    # Add positive pair.
    training_pairs.append({
        "question_id": question_id,
        "tender_id": tender_id,
        "chunk_id": positive_chunk_id,
        "text": [question_text, positive_chunk["text"]],
        "label": 1,
        "pair_type": "positive"
    })

    # Add negative pairs.
    question_negatives = negative_lookup.get(question_id, [])

    seen_negative_ids = set()

    for item in question_negatives:

        negative_chunk_id = item["negative_chunk_id"]

        if negative_chunk_id == positive_chunk_id:
            raise ValueError(
                f"Positive chunk found among negatives for {question_id}"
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

        if negative_chunk["tender_id"] not in TRAIN_TENDERS:
            raise ValueError(
                f"Test tender found in negatives: "
                f"{negative_chunk['tender_id']}"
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
        f"{question_id}: 1 positive, "
        f"{len(seen_negative_ids)} negatives"
    )


# --------------------------------------------------
# 6. Validate dataset
# --------------------------------------------------

label_counts = Counter(
    pair["label"] for pair in training_pairs
)

positive_count = label_counts[1]
negative_count = label_counts[0]

expected_questions = len(questions)

if positive_count != expected_questions:
    raise ValueError("Unexpected number of positive pairs.")

if len(questions) != 21:
    raise ValueError(
        f"Expected 21 training questions, found {len(questions)}"
    )

if negative_count != len(negatives):
    raise ValueError(
        "Some negative records were not included or were duplicated."
    )

if any(
    len(pair["text"]) != 2
    or not all(isinstance(value, str) and value.strip()
               for value in pair["text"])
    for pair in training_pairs
):
    raise ValueError("Invalid question-chunk text pair found.")


# --------------------------------------------------
# 7. Save training dataset
# --------------------------------------------------

with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
    for pair in training_pairs:
        file.write(
            json.dumps(pair, ensure_ascii=False) + "\n"
        )


# --------------------------------------------------
# 8. Print summary
# --------------------------------------------------

print("\n" + "=" * 50)
print("TRAINING DATASET PREPARATION COMPLETE")
print("=" * 50)

print(f"Training questions : {len(questions)}")
print(f"Positive pairs     : {positive_count}")
print(f"Negative pairs     : {negative_count}")
print(f"Total pairs        : {len(training_pairs)}")

print(f"\nSaved to: {OUTPUT_FILE}")
