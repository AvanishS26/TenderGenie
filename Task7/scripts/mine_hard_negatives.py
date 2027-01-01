
import json
import csv
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


# --------------------------------------------------
# 1. Paths and configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

CHUNKS_FILE = BASE_DIR / "data" / "chunks.jsonl"
QUESTIONS_FILE = BASE_DIR / "data" / "questions.csv"
MAPPING_FILE = BASE_DIR / "data" / "positive_chunk_mapping.csv"
OUTPUT_FILE = BASE_DIR / "data" / "hard_negatives.jsonl"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 20

TRAIN_TENDERS = {
    "Gem1", "Gem2", "Gem3", "Gem4",
    "Gem5", "Gem6", "Gem7"
}


# --------------------------------------------------
# 2. Load chunks
# --------------------------------------------------

chunks = []

with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
    for line in file:
        if line.strip():
            chunks.append(json.loads(line))

chunk_by_id = {chunk["chunk_id"]: chunk for chunk in chunks}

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
# 4. Load positive chunk mappings
# --------------------------------------------------

positive_mapping = {}

with open(MAPPING_FILE, "r", encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)

    for row in reader:
        positive_ids = [
            chunk_id.strip()
            for chunk_id in row["positive_chunk_ids"].split(";")
            if chunk_id.strip()
        ]

        positive_mapping[row["question_id"]] = positive_ids

print(f"Loaded {len(positive_mapping)} positive mappings.")


# --------------------------------------------------
# 5. Validate mappings
# --------------------------------------------------

for question in questions:

    question_id = question["question_id"]
    tender_id = question["tender_id"]

    if question_id not in positive_mapping:
        raise ValueError(f"Missing positive mapping: {question_id}")

    for positive_id in positive_mapping[question_id]:

        if positive_id not in chunk_by_id:
            raise ValueError(f"Missing positive chunk: {positive_id}")

        if chunk_by_id[positive_id]["tender_id"] != tender_id:
            raise ValueError(
                f"Wrong tender for {positive_id} in {question_id}"
            )

print("Positive mappings validated.")


# --------------------------------------------------
# 6. Load embedding model
# --------------------------------------------------

print("Loading embedding model...")

model = SentenceTransformer(MODEL_NAME, device="cpu")

print("Model loaded.")


# --------------------------------------------------
# 7. Generate chunk embeddings
# --------------------------------------------------

chunk_texts = [chunk["text"] for chunk in chunks]

print("Generating chunk embeddings...")

chunk_embeddings = model.encode(
    chunk_texts,
    convert_to_numpy=True,
    normalize_embeddings=True,
    show_progress_bar=True
)


# --------------------------------------------------
# 8. Mine hard negatives
# --------------------------------------------------

results = []

for question in questions:

    question_id = question["question_id"]
    question_text = question["question"]
    tender_id = question["tender_id"]

    positive_ids = set(positive_mapping[question_id])

    # Candidates must belong to the same training tender.
    # Exclude ALL positive chunks for this question.
    candidate_indices = [
        i for i, chunk in enumerate(chunks)
        if chunk["tender_id"] == tender_id
        and chunk["chunk_id"] not in positive_ids
    ]

    if not candidate_indices:
        print(f"WARNING: No candidates for {question_id}")
        continue

    question_embedding = model.encode(
        question_text,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    similarities = np.dot(
        chunk_embeddings[candidate_indices],
        question_embedding
    )

    ranked_positions = np.argsort(similarities)[::-1]

    selected_positions = ranked_positions[:TOP_K]

    for rank, position in enumerate(selected_positions, start=1):

        chunk_index = candidate_indices[position]
        negative_chunk = chunks[chunk_index]

        results.append({
            "question_id": question_id,
            "tender_id": tender_id,
            "question": question_text,
            "positive_chunk_ids": sorted(positive_ids),
            "negative_chunk_id": negative_chunk["chunk_id"],
            "negative_rank": rank,
            "similarity": float(similarities[position]),
            "negative_text": negative_chunk["text"]
        })

    print(
        f"{question_id}: "
        f"{len(positive_ids)} positives, "
        f"{len(selected_positions)} negatives"
    )


# --------------------------------------------------
# 9. Save results
# --------------------------------------------------

with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
    for item in results:
        file.write(json.dumps(item, ensure_ascii=False) + "\n")

print("\nHard-negative mining completed.")
print(f"Total negative pairs: {len(results)}")
print(f"Saved to: {OUTPUT_FILE}")
