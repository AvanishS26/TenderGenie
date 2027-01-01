import json
import re
from pathlib import Path

from transformers import AutoTokenizer


BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = BASE_DIR / "data" / "pages_text.jsonl"
OUTPUT_FILE = BASE_DIR / "data" / "chunks.jsonl"

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

CHUNK_SIZE = 350
OVERLAP = 50
STEP_SIZE = CHUNK_SIZE - OVERLAP


def clean_text(text):
    text = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def main():

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    tenders = {}

    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        for line in file:

            if not line.strip():
                continue

            record = json.loads(line)

            tender_id = record["tender_id"]
            page_number = record["page_number"]
            text = clean_text(record["text"])

            if not text:
                continue

            token_ids = tokenizer(
                text,
                add_special_tokens=False
            )["input_ids"]

            if not token_ids:
                continue

            tenders.setdefault(tender_id, []).append(
                (page_number, text, token_ids)
            )

    total_chunks = 0

    with open(OUTPUT_FILE, "w", encoding="utf-8") as output:

        for tender_id, pages in sorted(tenders.items()):

            pages.sort(key=lambda item: item[0])

            all_tokens = []
            token_pages = []

            for page_number, _, token_ids in pages:
                all_tokens.extend(token_ids)
                token_pages.extend(
                    [page_number] * len(token_ids)
                )

            chunk_number = 1
            start = 0

            while start < len(all_tokens):

                end = min(start + CHUNK_SIZE, len(all_tokens))

                chunk_tokens = all_tokens[start:end]

                chunk_text = tokenizer.decode(
                    chunk_tokens,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=True
                ).strip()

                # Verify the decoded text's actual token count.
                actual_count = len(
                    tokenizer(
                        chunk_text,
                        add_special_tokens=False
                    )["input_ids"]
                )

                # Reduce the chunk if decoding changes tokenization.
                while actual_count > CHUNK_SIZE:

                    end -= 1
                    chunk_tokens = all_tokens[start:end]

                    chunk_text = tokenizer.decode(
                        chunk_tokens,
                        skip_special_tokens=True,
                        clean_up_tokenization_spaces=True
                    ).strip()

                    actual_count = len(
                        tokenizer(
                            chunk_text,
                            add_special_tokens=False
                        )["input_ids"]
                    )

                if not chunk_text:
                    break

                source_pages = sorted(
                    set(token_pages[start:end])
                )

                chunk = {
                    "chunk_id": f"{tender_id}_chunk_{chunk_number}",
                    "tender_id": tender_id,
                    "page_start": min(source_pages),
                    "page_end": max(source_pages),
                    "source_pages": source_pages,
                    "word_count": len(chunk_text.split()),
                    "token_count": actual_count,
                    "text": chunk_text
                }

                output.write(
                    json.dumps(chunk, ensure_ascii=False) + "\n"
                )

                total_chunks += 1
                chunk_number += 1

                if end == len(all_tokens):
                    break

                start = max(start + 1, end - OVERLAP)

            print(
                f"{tender_id}: {len(all_tokens)} source tokens processed"
            )

    print("\nToken-based chunking completed!")
    print(f"Total tenders: {len(tenders)}")
    print(f"Total chunks: {total_chunks}")
    print(f"Maximum chunk size: {CHUNK_SIZE} tokens")
    print(f"Overlap: {OVERLAP} tokens")
    print(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
