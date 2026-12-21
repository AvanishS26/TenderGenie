
import csv
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

QUESTIONS_FILE = BASE_DIR / "data" / "questions.csv"
CHUNKS_FILE = BASE_DIR / "data" / "chunks.jsonl"

# Load available chunk IDs
chunk_ids = set()

with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
    for line in file:
        chunk = json.loads(line)
        chunk_ids.add(chunk["chunk_id"])

# Validate questions
with open(QUESTIONS_FILE, "r", encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)
    questions = list(reader)

errors = []

if len(questions) != 30:
    errors.append(f"Expected 30 questions, found {len(questions)}")

question_ids = set()

for row in questions:
    qid = row["question_id"]
    positive_id = row["positive_chunk_id"]

    if qid in question_ids:
        errors.append(f"Duplicate question ID: {qid}")

    question_ids.add(qid)

    if positive_id not in chunk_ids:
        errors.append(
            f"Positive chunk not found: {positive_id} ({qid})"
        )

    if row["tender_id"] not in positive_id:
        errors.append(f"Tender ID mismatch: {qid}")

print("\nValidation results")
print("------------------")
print("Total questions:", len(questions))
print("Unique question IDs:", len(question_ids))
print("Available chunks:", len(chunk_ids))

if errors:
    print("\nErrors found:")
    for error in errors:
        print("-", error)
else:
    print("\nAll structural checks passed!")
