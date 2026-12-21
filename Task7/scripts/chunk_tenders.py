
import json
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data" / "pages_text.jsonl"
OUTPUT_FILE = BASE_DIR / "data" / "chunks.jsonl"

CHUNK_SIZE = 500
OVERLAP = 75
STEP_SIZE = CHUNK_SIZE - OVERLAP


def clean_text(text):
    # Remove unwanted control characters
    text = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", " ", text)

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def main():
    tenders = {}

    # Read extracted page text
    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)

            tender_id = record["tender_id"]
            page_number = record["page_number"]
            text = clean_text(record["text"])

            if not text:
                continue

            tenders.setdefault(tender_id, []).append(
                (page_number, text)
            )

    total_chunks = 0

    with open(OUTPUT_FILE, "w", encoding="utf-8") as output:

        for tender_id, pages in sorted(tenders.items()):

            pages.sort(key=lambda x: x[0])

            words = []
            word_pages = []

            # Combine all pages while tracking their page numbers
            for page_number, page_text in pages:
                page_words = page_text.split()

                words.extend(page_words)
                word_pages.extend([page_number] * len(page_words))

            # Create overlapping chunks
            chunk_number = 1

            for start in range(0, len(words), STEP_SIZE):

                end = min(start + CHUNK_SIZE, len(words))

                chunk_words = words[start:end]

                if not chunk_words:
                    break

                source_pages = sorted(set(word_pages[start:end]))

                chunk = {
                    "chunk_id": f"{tender_id}_chunk_{chunk_number}",
                    "tender_id": tender_id,
                    "page_start": min(source_pages),
                    "page_end": max(source_pages),
                    "source_pages": source_pages,
                    "word_count": len(chunk_words),
                    "text": " ".join(chunk_words)
                }

                output.write(
                    json.dumps(chunk, ensure_ascii=False) + "\n"
                )

                total_chunks += 1
                chunk_number += 1

                if end == len(words):
                    break

            print(
                f"{tender_id}: {len(words)} words processed"
            )

    print("\nChunking completed!")
    print(f"Total tenders: {len(tenders)}")
    print(f"Total chunks: {total_chunks}")
    print(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
