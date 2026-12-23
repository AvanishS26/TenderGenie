
import json
from pathlib import Path
from transformers import AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

def format_example(example):
    messages = [
        {
            "role": "system",
            "content": (
                "You are a tender information extraction assistant. "
                "Answer the question using only the provided tender text. "
                "Be accurate and concise. Do not invent information."
            )
        },
        {
            "role": "user",
            "content": (
                f"Question: {example['instruction']}\n\n"
                f"Tender text:\n{example['input']}"
            )
        },
        {
            "role": "assistant",
            "content": example["output"]
        }
    ]

    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False
    )

def process_file(input_name, output_name):
    input_path = DATA_DIR / input_name
    output_path = DATA_DIR / output_name

    count = 0

    with open(input_path, "r", encoding="utf-8") as infile, \
         open(output_path, "w", encoding="utf-8") as outfile:

        for line in infile:
            if not line.strip():
                continue

            example = json.loads(line)

            formatted = {
                "text": format_example(example),
                "tender_id": example["tender_id"]
            }

            outfile.write(
                json.dumps(formatted, ensure_ascii=False) + "\n"
            )

            count += 1

    print(f"{output_name}: {count} examples")

process_file("train.jsonl", "train_formatted.jsonl")
process_file("validation.jsonl", "validation_formatted.jsonl")

print("\nFormatting completed!")
