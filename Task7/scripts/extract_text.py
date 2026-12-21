
import json
from pathlib import Path
import fitz  # PyMuPDF


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
PDF_DIR = BASE_DIR / "Tenders"
OUTPUT_FILE = BASE_DIR / "data" / "pages_text.jsonl"

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

pdf_files = sorted(PDF_DIR.rglob("*.pdf"))

if not pdf_files:
    raise FileNotFoundError(f"No PDF files found inside: {PDF_DIR}")

total_pages = 0
empty_pages = 0

with open(OUTPUT_FILE, "w", encoding="utf-8") as output:

    for pdf_path in pdf_files:

        tender_id = pdf_path.stem

        print(f"Processing: {tender_id}")

        try:
            document = fitz.open(pdf_path)

            for page_index, page in enumerate(document):

                text = page.get_text("text").strip()

                record = {
                    "tender_id": tender_id,
                    "page_number": page_index + 1,
                    "pdf_path": str(pdf_path.relative_to(BASE_DIR)),
                    "text": text,
                    "character_count": len(text)
                }

                output.write(json.dumps(record, ensure_ascii=False) + "\n")

                total_pages += 1

                if not text:
                    empty_pages += 1

            document.close()

        except Exception as error:
            print(f"Error processing {pdf_path}: {error}")

print("\nExtraction completed!")
print(f"PDF files processed: {len(pdf_files)}")
print(f"Total pages: {total_pages}")
print(f"Pages with extracted text: {total_pages - empty_pages}")
print(f"Pages with no extracted text: {empty_pages}")
print(f"Output saved to: {OUTPUT_FILE}")
