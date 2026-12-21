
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
# 4. Load embedding model
# --------------------------------------------------

print("Loading embedding model...")

model = SentenceTransformer(MODEL_NAME, device="cpu")

print("Model loaded.")


# --------------------------------------------------
# 5. Generate chunk embeddings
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
# 6. Mine hard negatives
# --------------------------------------------------

results = []

for index, question in enumerate(questions):

    question_text = question["question"]
    positive_chunk_id = question["positive_chunk_id"]

    # Find chunks belonging to the same tender.
    candidate_indices = [
        i for i, chunk in enumerate(chunks)
        if chunk["tender_id"] in TRAIN_TENDERS
        and chunk["chunk_id"] != positive_chunk_id
    ]

    if not candidate_indices:
        print(f"WARNING: No candidates for {question['question_id']}")
        continue

    # Embed the question.
    question_embedding = model.encode(
        question_text,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    # Calculate cosine similarity.
    similarities = np.dot(
        chunk_embeddings[candidate_indices],
        question_embedding
    )

    # Sort candidates by similarity, highest first.
    ranked_positions = np.argsort(similarities)[::-1]

    selected_positions = ranked_positions[:TOP_K]

    for rank, position in enumerate(selected_positions, start=1):

        chunk_index = candidate_indices[position]
        negative_chunk = chunks[chunk_index]

        results.append({
            "question_id": question["question_id"],
            "tender_id": question["tender_id"],
            "question": question_text,
            "positive_chunk_id": positive_chunk_id,
            "negative_chunk_id": negative_chunk["chunk_id"],
            "negative_rank": rank,
            "similarity": float(similarities[position]),
            "negative_text": negative_chunk["text"]
        })

    print(
        f"{question['question_id']}: "
        f"mined {len(selected_positions)} negatives"
    )


# --------------------------------------------------
# 7. Save results
# --------------------------------------------------

with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
    for item in results:
        file.write(json.dumps(item, ensure_ascii=False) + "\n")

print("\nHard-negative mining completed.")
print(f"Total negative pairs: {len(results)}")
print(f"Saved to: {OUTPUT_FILE}")
