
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
MAPPING_FILE = BASE_DIR / "data" / "positive_chunk_mapping.csv"

RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BASE_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

MODELS = {
    "zero_shot": BASE_MODEL,
    "original_fine_tuned": str(
        BASE_DIR / "models" / "fine_tuned_reranker"
    ),
    "token350_fine_tuned": str(
        BASE_DIR / "models" / "fine_tuned_reranker_token350"
    )
}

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

chunk_ids = {chunk["chunk_id"] for chunk in chunks}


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
# 4. Load multi-positive mappings
# --------------------------------------------------

positive_mapping = {}

with open(MAPPING_FILE, "r", encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)

    for row in reader:
        positive_mapping[row["question_id"]] = set(
            chunk_id.strip()
            for chunk_id in row["positive_chunk_ids"].split(";")
            if chunk_id.strip()
        )

for question in questions:
    question_id = question["question_id"]

    if question_id not in positive_mapping:
        raise ValueError(f"Missing positive mapping: {question_id}")

    missing = positive_mapping[question_id] - chunk_ids

    if missing:
        raise ValueError(
            f"Missing positive chunks for {question_id}: {missing}"
        )

    for positive_id in positive_mapping[question_id]:
        matching_chunk = next(
            chunk for chunk in chunks
            if chunk["chunk_id"] == positive_id
        )

        if matching_chunk["tender_id"] != question["tender_id"]:
            raise ValueError(
                f"Wrong-tender positive mapping: {positive_id}"
            )

print("Multi-positive mappings validated.")

total_relevant = sum(
    len(positive_mapping[q["question_id"]])
    for q in questions
)

print(f"Total relevant test chunks: {total_relevant}")


# --------------------------------------------------
# 5. Evaluation function
# --------------------------------------------------

def evaluate_model(model_name, model_path):

    print("\n" + "=" * 60)
    print(f"Evaluating: {model_name}")
    print("=" * 60)

    model = CrossEncoder(
        model_path,
        device="cpu",
        max_length=512
    )

    question_results = []

    for question in questions:

        question_id = question["question_id"]
        tender_id = question["tender_id"]
        question_text = question["question"]

        relevant_ids = positive_mapping[question_id]

        # Same-tender candidates only.
        candidate_chunks = [
            chunk for chunk in chunks
            if chunk["tender_id"] == tender_id
        ]

        pairs = [
            [question_text, chunk["text"]]
            for chunk in candidate_chunks
        ]

        scores = model.predict(
            pairs,
            show_progress_bar=False
        )

        ranked_chunks = sorted(
            zip(candidate_chunks, scores),
            key=lambda item: float(item[1]),
            reverse=True
        )

        ranked_ids = [
            chunk["chunk_id"]
            for chunk, score in ranked_chunks
        ]

        # Rank of every relevant chunk.
        relevant_ranks = sorted(
            ranked_ids.index(chunk_id) + 1
            for chunk_id in relevant_ids
        )

        # Recall@5: fraction of relevant chunks in top 5.
        retrieved_relevant = sum(
            1 for chunk_id in ranked_ids[:5]
            if chunk_id in relevant_ids
        )

        recall_at_5 = (
            retrieved_relevant / len(relevant_ids)
        )

        # MRR@10: reciprocal rank of first relevant chunk.
        first_relevant_rank = relevant_ranks[0]

        reciprocal_rank_at_10 = (
            1 / first_relevant_rank
            if first_relevant_rank <= 10 else 0
        )

        # NDCG@10: multiple relevant chunks.
        dcg = sum(
            1 / np.log2(rank + 1)
            for rank in relevant_ranks
            if rank <= 10
        )

        ideal_relevant_count = min(len(relevant_ids), 10)

        idcg = sum(
            1 / np.log2(rank + 1)
            for rank in range(1, ideal_relevant_count + 1)
        )

        ndcg_at_10 = dcg / idcg if idcg > 0 else 0

        question_results.append({
            "question_id": question_id,
            "tender_id": tender_id,
            "relevant_chunk_ids": sorted(relevant_ids),
            "relevant_ranks": relevant_ranks,
            "candidate_count": len(candidate_chunks),
            "recall_at_5": float(recall_at_5),
            "reciprocal_rank_at_10": float(
                reciprocal_rank_at_10
            ),
            "ndcg_at_10": float(ndcg_at_10)
        })

        print(
            f"{question_id}: "
            f"Relevant ranks = {relevant_ranks}, "
            f"Recall@5 = {recall_at_5:.4f}"
        )

    metrics = {
        "recall_at_5": float(np.mean([
            result["recall_at_5"]
            for result in question_results
        ])),
        "mrr_at_10": float(np.mean([
            result["reciprocal_rank_at_10"]
            for result in question_results
        ])),
        "ndcg_at_10": float(np.mean([
            result["ndcg_at_10"]
            for result in question_results
        ]))
    }

    print("\nModel metrics:")
    print(f"Recall@5 : {metrics['recall_at_5']:.4f}")
    print(f"MRR@10   : {metrics['mrr_at_10']:.4f}")
    print(f"NDCG@10  : {metrics['ndcg_at_10']:.4f}")

    output_file = RESULTS_DIR / f"{model_name}_results.json"

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump({
            "model": model_name,
            "test_tenders": sorted(TEST_TENDERS),
            "candidate_scope": "same tender",
            "candidate_chunk_count_total": len(chunks),
            "test_question_count": len(questions),
            "total_relevant_chunk_assignments": total_relevant,
            "metric_definitions": {
                "recall_at_5": "Fraction of relevant chunks retrieved in top 5, averaged over questions.",
                "mrr_at_10": "Reciprocal rank of first relevant chunk, averaged over questions.",
                "ndcg_at_10": "NDCG using all relevant chunks, cutoff 10."
            },
            "metrics": metrics,
            "question_results": question_results
        }, file, indent=4)

    print(f"Saved: {output_file}")

    return metrics


# --------------------------------------------------
# 6. Evaluate all three models
# --------------------------------------------------

comparison = {}

for model_name, model_path in MODELS.items():
    comparison[model_name] = evaluate_model(
        model_name,
        model_path
    )


# --------------------------------------------------
# 7. Save combined comparison
# --------------------------------------------------

comparison_file = RESULTS_DIR / "model_comparison_token350.json"

with open(comparison_file, "w", encoding="utf-8") as file:
    json.dump(comparison, file, indent=4)


# --------------------------------------------------
# 8. Display final comparison
# --------------------------------------------------

print("\n" + "=" * 65)
print("RERANKER MODEL COMPARISON")
print("=" * 65)

print(
    f"{'Model':<25}"
    f"{'Recall@5':>12}"
    f"{'MRR@10':>12}"
    f"{'NDCG@10':>12}"
)

print("-" * 65)

for model_name, metrics in comparison.items():
    print(
        f"{model_name:<25}"
        f"{metrics['recall_at_5']:>12.4f}"
        f"{metrics['mrr_at_10']:>12.4f}"
        f"{metrics['ndcg_at_10']:>12.4f}"
    )

print("\nComparison saved to:", comparison_file)
