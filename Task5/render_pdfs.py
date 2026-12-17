
import pymupdf
from pathlib import Path

BASE_DIR = Path(__file__).parent
INPUT_DIR = BASE_DIR / "tenders"
OUTPUT_DIR = BASE_DIR / "rendered_pages"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

for pdf_path in INPUT_DIR.rglob("*.pdf"):

    tender_name = pdf_path.stem
    source = pdf_path.parent.name

    output_folder = OUTPUT_DIR / source / tender_name
    output_folder.mkdir(parents=True, exist_ok=True)

    try:
        doc = pymupdf.open(pdf_path)

        for i, page in enumerate(doc):
            pix = page.get_pixmap(dpi=200)
            image_path = output_folder / f"page_{i+1:03}.png"
            pix.save(image_path)

        print(f"Processed: {pdf_path.name} ({doc.page_count} pages)")
        doc.close()

    except Exception as e:
        print(f"Error processing {pdf_path.name}: {e}")

print("\nPDF rendering completed!")
