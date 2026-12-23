
import json
import re
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel


# 1. Configuration

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models" / "lora_model"
RESULTS_DIR = BASE_DIR / "results"

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
TEST_FILE = DATA_DIR / "test_formatted.jsonl"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Device:", device)


# 2. Load tokenizer

print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token


# 3. Load base model and LoRA adapter

print("\nLoading base model...")

base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    device_map="auto",
    use_kernels=False
)

print("Loading LoRA adapter...")

model = PeftModel.from_pretrained(
    base_model,
    MODEL_DIR
)

model.eval()

print("LoRA model loaded successfully.")


# 4. Load test dataset

test_examples = []

with open(TEST_FILE, "r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            test_examples.append(json.loads(line))

print("Test examples:", len(test_examples))


# 5. Extract JSON from generated text

def extract_json(text):

    # Try parsing the complete output first.
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        pass

    # Otherwise find the first JSON object.
    match = re.search(r"\{.*?\}", text, re.DOTALL)

    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    return None


# 6. Evaluate each example

fields = [
    "tender_number",
    "bid_end_date",
    "emd_amount",
    "organisation"
]

correct = {field: 0 for field in fields}

predictions = []

print("\n========== LORA MODEL EVALUATION ==========")

for index, example in enumerate(test_examples):

    messages = example["messages"]

    prompt_messages = messages[:-1]

    expected = json.loads(
        messages[-1]["content"]
    )

    prompt = tokenizer.apply_chat_template(
        prompt_messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    )

    model_device = next(model.parameters()).device

    inputs = {
        key: value.to(model_device)
        for key, value in inputs.items()
    }

    with torch.no_grad():

        outputs = model.generate(
            **inputs,
            max_new_tokens=160,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )

    generated_tokens = outputs[
        :, inputs["input_ids"].shape[1]:
    ]

    generated_text = tokenizer.decode(
        generated_tokens[0],
        skip_special_tokens=True
    )

    predicted = extract_json(generated_text)

    print(f"\n========== TEST EXAMPLE {index + 1} ==========")

    print("\nEXPECTED:")
    print(json.dumps(expected, indent=4))

    print("\nPREDICTED:")
    print(generated_text)

    if predicted is None:
        print("\nInvalid JSON generated.")
        predicted = {}

    example_result = {
        "example_number": index + 1,
        "expected": expected,
        "predicted": predicted,
        "field_results": {}
    }

    for field in fields:

        expected_value = str(expected.get(field, ""))
        predicted_value = str(predicted.get(field, ""))

        is_correct = expected_value == predicted_value

        if is_correct:
            correct[field] += 1

        example_result["field_results"][field] = {
            "expected": expected_value,
            "predicted": predicted_value,
            "correct": is_correct
        }

        print(
            f"{field}: "
            f"{'CORRECT' if is_correct else 'INCORRECT'}"
        )

    predictions.append(example_result)


# 7. Calculate exact-match accuracy

total_examples = len(test_examples)

metrics = {}

print("\n")
print("=" * 55)
print("LORA MODEL EVALUATION RESULTS")
print("=" * 55)

total_correct = 0

for field in fields:

    accuracy = correct[field] / total_examples * 100

    metrics[field] = {
        "correct": correct[field],
        "total": total_examples,
        "accuracy": accuracy
    }

    total_correct += correct[field]

    print(
        f"{field}: "
        f"{correct[field]}/{total_examples} "
        f"({accuracy:.2f}%)"
    )

total_fields = total_examples * len(fields)

overall_accuracy = total_correct / total_fields * 100

print("-" * 55)

print(
    f"Overall field accuracy: "
    f"{total_correct}/{total_fields} "
    f"({overall_accuracy:.2f}%)"
)


# 8. Save evaluation results

results = {
    "method": "LoRA",
    "test_examples": total_examples,
    "correct_fields": total_correct,
    "total_fields": total_fields,
    "overall_accuracy": overall_accuracy,
    "field_metrics": metrics,
    "predictions": predictions
}

output_file = RESULTS_DIR / "lora_evaluation_results.json"

with open(output_file, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=4, ensure_ascii=False)

print("\nResults saved to:", output_file)
