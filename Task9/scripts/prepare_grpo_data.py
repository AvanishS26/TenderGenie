
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = PROJECT_ROOT / "Task8" / "8b" / "data" / "train.jsonl"
OUTPUT_FILE = PROJECT_ROOT / "Task9" / "data" / "grpo_train.jsonl"


SYSTEM_PROMPT = """You are a tender information extraction assistant.

Extract the following four fields from the provided tender text:
1. tender_number
2. bid_end_date
3. emd_amount
4. organisation

Return only a valid JSON object with these exact four keys.
Do not add explanations or markdown.
Use the information provided in the tender text.
Do not invent missing values."""


def main():

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    records = []

    with open(INPUT_FILE, "r", encoding="utf-8") as file:

        for line in file:

            if not line.strip():
                continue

            example = json.loads(line)

            prompt = [
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT
                },
                {
                    "role": "user",
                    "content": example["input"]
                }
            ]

            ground_truth = example["output"]

            records.append({
                "prompt": prompt,
                "ground_truth": json.dumps(
                    ground_truth,
                    ensure_ascii=False
                ),
                "tender_id": example["tender_id"]
            })

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:

        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    print("GRPO dataset prepared successfully.")
    print("Total examples:", len(records))
    print("Output file:", OUTPUT_FILE)

    print("\nFirst example:")
    print(json.dumps(records[0], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
