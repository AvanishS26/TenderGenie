
import pymupdf
import json
from pathlib import Path


def main() -> None:

    folder = Path("pdf_documents")

    try:
        with open("inventory.jsonl", "w", encoding="utf-8") as file:

            for pdf_path in folder.glob("*.pdf"):

                try:
                    with pymupdf.open(pdf_path) as pdf:

                        for page_index in range(pdf.page_count):

                            page = pdf.load_page(page_index)

                            width = page.rect.width
                            height = page.rect.height

                            has_text_layer = bool(page.get_text().strip())

                            record = {
                                "file": pdf_path.name,
                                "page": page_index + 1,
                                "width": width,
                                "height": height,
                                "has_text_layer": has_text_layer
                            }

                            file.write(json.dumps(record) + "\n")

                    print(f"Processed: {pdf_path.name}")

                except Exception as e:
                    print(f"File could not be processed: {pdf_path.name}: {e}")
                    continue

        print("PDF inventory created successfully!")

    except Exception as e:
        print(f"Error creating inventory: {e}")



main()
