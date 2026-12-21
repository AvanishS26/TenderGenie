
import csv
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

QUESTIONS_FILE = BASE_DIR / "data" / "questions.csv"
CHUNKS_FILE = BASE_DIR / "data" / "chunks.jsonl"
OUTPUT_FILE = BASE_DIR / "results" / "positive_chunk_review.txt"

# Load all chunks
chunks = {}

with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
    for line in file:
        chunk = json.loads(line)
        chunks[chunk["chunk_id"]] = chunk

# Load questions
with open(QUESTIONS_FILE, "r", encoding="utf-8-sig", newline="") as file:
    questions = list(csv.DictReader(file))

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

with open(OUTPUT_FILE, "w", encoding="utf-8") as output:
    for question in questions:
        chunk_id = question["positive_chunk_id"]
        chunk = chunks[chunk_id]

        output.write("=" * 90 + "\n")
        output.write(f"Question ID: {question['question_id']}\n")
        output.write(f"Tender ID: {question['tender_id']}\n")
        output.write(f"Positive Chunk: {chunk_id}\n")
        output.write(f"Pages: {chunk['page_start']} - {chunk['page_end']}\n")

        output.write("\nQUESTION:\n")
        output.write(question["question"] + "\n")

        output.write("\nEXPECTED ANSWER:\n")
        output.write(question["answer"] + "\n")

        output.write("\nPOSITIVE CHUNK TEXT:\n")
        output.write(chunk["text"] + "\n\n")

print("Positive chunk review report generated!")
print(f"Questions reviewed: {len(questions)}")
print(f"Output: {OUTPUT_FILE}")
