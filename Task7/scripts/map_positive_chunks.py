import json
import csv
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


BASE_DIR = Path("Task7/data")
BACKUP_DIR = BASE_DIR / "backup_before_token_chunking_20270101_163908"

OLD_CHUNKS_FILE = BACKUP_DIR / "chunks.jsonl"
NEW_CHUNKS_FILE = BASE_DIR / "chunks.jsonl"
QUESTIONS_FILE = BACKUP_DIR / "questions.csv"

OUTPUT_FILE = BASE_DIR / "answer_mapping_candidates.csv"


def load_jsonl(path):
    records = []

    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))

    return records


new_chunks = load_jsonl(NEW_CHUNKS_FILE)

with open(
    QUESTIONS_FILE,
    "r",
    encoding="utf-8-sig",
    newline=""
) as file:
    questions = list(csv.DictReader(file))


results = []

for question in questions:

    candidates = [
        chunk for chunk in new_chunks
        if chunk["tender_id"] == question["tender_id"]
    ]

    # Compare the expected answer with each new chunk.
    texts = [question["answer"]] + [
        chunk["text"] for chunk in candidates
    ]

    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        sublinear_tf=True
    )

    matrix = vectorizer.fit_transform(texts)

    similarities = cosine_similarity(
        matrix[0:1],
        matrix[1:]
    )[0]

    ranked = sorted(
        zip(candidates, similarities),
        key=lambda item: item[1],
        reverse=True
    )

    for rank, (candidate, score) in enumerate(
        ranked[:3],
        start=1
    ):
        results.append({
            "question_id": question["question_id"],
            "tender_id": question["tender_id"],
            "question": question["question"],
            "expected_answer": question["answer"],
            "candidate_rank": rank,
            "new_chunk_id": candidate["chunk_id"],
            "answer_similarity": round(float(score), 4),
            "page_start": candidate["page_start"],
            "page_end": candidate["page_end"],
            "candidate_text": candidate["text"]
        })


fieldnames = [
    "question_id",
    "tender_id",
    "question",
    "expected_answer",
    "candidate_rank",
    "new_chunk_id",
    "answer_similarity",
    "page_start",
    "page_end",
    "candidate_text"
]

with open(
    OUTPUT_FILE,
    "w",
    encoding="utf-8-sig",
    newline=""
) as file:
    writer = csv.DictWriter(file, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(results)


print("Answer-based candidate generation completed.")
print("Questions processed:", len(questions))
print("Candidates generated:", len(results))
print("Output:", OUTPUT_FILE)
