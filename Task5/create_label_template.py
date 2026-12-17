
import csv
from pathlib import Path

BASE_DIR = Path(__file__).parent
IMAGE_DIR = BASE_DIR / "rendered_pages"
ANNOTATION_DIR = BASE_DIR / "annotations"

ANNOTATION_DIR.mkdir(exist_ok=True)

output_file = ANNOTATION_DIR / "page_labels.csv"

rows = []

for image_path in sorted(IMAGE_DIR.rglob("*.png")):

    tender_folder = image_path.parent
    source = tender_folder.parent.name
    tender_id = tender_folder.name

    page_number = int(
        image_path.stem.replace("page_", "")
    )

    rows.append({
        "source": source,
        "tender_id": tender_id,
        "page_number": page_number,
        "image_path": str(image_path.relative_to(BASE_DIR)),
        "label": ""
    })

with open(output_file, "w", newline="", encoding="utf-8") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "source",
            "tender_id",
            "page_number",
            "image_path",
            "label"
        ]
    )

    writer.writeheader()
    writer.writerows(rows)

print(f"Total pages found: {len(rows)}")
print(f"Annotation template created: {output_file}")
