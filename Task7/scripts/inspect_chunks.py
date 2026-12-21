
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = BASE_DIR / "data" / "chunks.jsonl"

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    for line in file:
        chunk = json.loads(line)

        if chunk["tender_id"] == "Gem3":
            print("\n" + "=" * 70)
            print("Chunk ID:", chunk["chunk_id"])
            print("Pages:", chunk["page_start"], "-", chunk["page_end"])
            print("Words:", chunk["word_count"])
            print("-" * 70)
            print(chunk["text"][:1200])
