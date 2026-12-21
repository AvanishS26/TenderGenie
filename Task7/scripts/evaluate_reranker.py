
import json
import csv
from pathlib import Path

import numpy as np
from sentence_transformers import CrossEncoder


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

CHUNKS_FILE = BASE_DIR / "data" / "chunks.jsonl"
QUESTIONS_FILE = BASE_DIR / "data" / "questions.csv"
RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = str(
    BASE_DIR / "models" / "fine_tuned_reranker"
)

TEST_TENDERS = {"Gem8", "Gem9", "Gem10"}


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
# 3. Load test questions
# --------------------------------------------------

questions = []

with open(QUESTIONS_FILE, "r", encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)

    for row in reader:
        if row["tender_id"] in TEST_TENDERS:
            questions.append(row)

print(f"Loaded {len(questions)} test questions.")


# --------------------------------------------------
# 4. Load pretrained cross-encoder
# --------------------------------------------------

print("\nLoading pretrained cross-encoder...")

model = CrossEncoder(
    MODEL_NAME,
    device="cpu",
    max_length=512
)

print("Model loaded.")


# --------------------------------------------------
# 5. Evaluate each question
# --------------------------------------------------

question_results = []

for question in questions:

    question_id = question["question_id"]
    tender_id = question["tender_id"]
    question_text = question["question"]
    positive_chunk_id = question["positive_chunk_id"]

    # Select chunks from the same tender.
    candidate_chunks = chunks

    # Confirm that the positive chunk exists.
    positive_ids = [
        chunk["chunk_id"] for chunk in candidate_chunks
    ]

    if positive_chunk_id not in positive_ids:
        raise ValueError(
            f"Positive chunk {positive_chunk_id} "
            f"not found for {question_id}"
        )

    # Create question-chunk pairs.
    pairs = [
        [question_text, chunk["text"]]
        for chunk in candidate_chunks
    ]

    # Score all candidate pairs.
    scores = model.predict(
        pairs,
        show_progress_bar=False
    )

    # Rank chunks by descending score.
    ranked_chunks = sorted(
        zip(candidate_chunks, scores),
        key=lambda item: float(item[1]),
        reverse=True
    )

    # Find the positive chunk's rank.
    positive_rank = next(
        rank
        for rank, (chunk, score) in enumerate(
            ranked_chunks, start=1
        )
        if chunk["chunk_id"] == positive_chunk_id
    )

    recall_at_5 = 1 if positive_rank <= 5 else 0

    reciprocal_rank_at_10 = (
        1 / positive_rank if positive_rank <= 10 else 0
    )

    ndcg_at_10 = (
        1 / np.log2(positive_rank + 1)
        if positive_rank <= 10 else 0
    )

    question_results.append({
        "question_id": question_id,
        "tender_id": tender_id,
        "positive_chunk_id": positive_chunk_id,
        "positive_rank": positive_rank,
        "candidate_count": len(candidate_chunks),
        "recall_at_5": recall_at_5,
        "reciprocal_rank_at_10": reciprocal_rank_at_10,
        "ndcg_at_10": ndcg_at_10
    })

    print(
        f"{question_id}: "
        f"Positive rank = {positive_rank}/{len(candidate_chunks)}"
    )


# --------------------------------------------------
# 6. Calculate overall metrics
# --------------------------------------------------

recall_5 = np.mean([
    result["recall_at_5"]
    for result in question_results
])

mrr_10 = np.mean([
    result["reciprocal_rank_at_10"]
    for result in question_results
])

ndcg_10 = np.mean([
    result["ndcg_at_10"]
    for result in question_results
])


# --------------------------------------------------
# 7. Display results
# --------------------------------------------------

print("\n" + "=" * 55)
print("ZERO-SHOT CROSS-ENCODER EVALUATION")
print("=" * 55)

print(f"Test questions : {len(question_results)}")
print(f"Recall@5       : {recall_5:.4f}")
print(f"MRR@10         : {mrr_10:.4f}")
print(f"NDCG@10        : {ndcg_10:.4f}")


# --------------------------------------------------
# 8. Save detailed results
# --------------------------------------------------

output_file = RESULTS_DIR / "fine_tuned_results.json"

with open(output_file, "w", encoding="utf-8") as file:
    json.dump(
        {
            "model": MODEL_NAME,
            "test_tenders": sorted(TEST_TENDERS),
            "metrics": {
                "recall_at_5": float(recall_5),
                "mrr_at_10": float(mrr_10),
                "ndcg_at_10": float(ndcg_10)
            },
            "question_results": question_results
        },
        file,
        indent=4
    )

print(f"\nDetailed results saved to: {output_file}")
