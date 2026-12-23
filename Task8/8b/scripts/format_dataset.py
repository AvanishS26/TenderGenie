
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

SYSTEM_PROMPT = """
You are a tender information extraction assistant.

Extract the following four fields from the provided tender text:
1. tender_number
2. bid_end_date
3. emd_amount
4. organisation

Return only a valid JSON object with these exact four keys.
Do not add explanations or markdown.
Use the information provided in the tender text.
Do not invent missing values.
"""

def format_dataset(input_filename, output_filename):
    input_path = DATA_DIR / input_filename
    output_path = DATA_DIR / output_filename

    formatted_count = 0

    with open(input_path, "r", encoding="utf-8") as infile, \
         open(output_path, "w", encoding="utf-8") as outfile:

        for line_number, line in enumerate(infile, start=1):
            if not line.strip():
                continue

            example = json.loads(line)

            # Convert expected JSON answer into text
            answer = json.dumps(
                example["output"],
                ensure_ascii=False
            )

            # Create chat messages
            formatted_example = {
                "messages": [
                    {
                        "role": "system",
                        "content": SYSTEM_PROMPT.strip()
                    },
                    {
                        "role": "user",
                        "content": example["input"]
                    },
                    {
                        "role": "assistant",
                        "content": answer
                    }
                ]
            }

            outfile.write(
                json.dumps(formatted_example, ensure_ascii=False) + "\n"
            )

            formatted_count += 1

    print(f"{input_filename} -> {output_filename}: {formatted_count} examples")


# Format all three splits
format_dataset("train.jsonl", "train_formatted.jsonl")
format_dataset("validation.jsonl", "validation_formatted.jsonl")
format_dataset("test.jsonl", "test_formatted.jsonl")

print("\nDataset formatting completed!")
