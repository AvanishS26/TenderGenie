
import json
import re
import torch

from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"

TEST_FILE = DATA_DIR / "test_formatted.jsonl"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

FIELDS = [
    "tender_number",
    "bid_end_date",
    "emd_amount",
    "organisation"
]


# --------------------------------------------------
# 2. Load test dataset
# --------------------------------------------------

test_examples = []

with open(TEST_FILE, "r", encoding="utf-8") as file:
    for line in file:
        if line.strip():
            test_examples.append(json.loads(line))

print("Test examples:", len(test_examples))


# --------------------------------------------------
# 3. Load pretrained model
# --------------------------------------------------

print("\nLoading pretrained model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

if torch.cuda.is_available():
    dtype = torch.float16
    device = "cuda"
else:
    dtype = torch.float32
    device = "cpu"

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=dtype
)

model.to(device)
model.eval()

print("Model loaded on:", device)


# --------------------------------------------------
# 4. Helper to extract JSON from prediction
# --------------------------------------------------

def extract_json(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Try to find a JSON object inside the response
    match = re.search(r"\{.*\}", text, re.DOTALL)

    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    return {}


# --------------------------------------------------
# 5. Run inference and calculate exact match
# --------------------------------------------------

correct = {field: 0 for field in FIELDS}
results = []

for index, example in enumerate(test_examples, start=1):

    messages = example["messages"]

    # Use system and user messages only.
    # The assistant answer is the expected ground truth.
    prompt_messages = messages[:2]

    expected = json.loads(messages[2]["content"])

    prompt = tokenizer.apply_chat_template(
        prompt_messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    ).to(device)

    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=160,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    # Decode only newly generated tokens
    generated_ids = output_ids[0][inputs["input_ids"].shape[1]:]

    prediction_text = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True
    ).strip()

    predicted = extract_json(prediction_text)

    # Compare each field
    example_correct = {}

    for field in FIELDS:

        predicted_value = str(predicted.get(field, "")).strip()
        expected_value = str(expected[field]).strip()

        is_correct = predicted_value == expected_value

        if is_correct:
            correct[field] += 1

        example_correct[field] = is_correct

    results.append({
        "example_number": index,
        "expected": expected,
        "predicted": predicted,
        "raw_response": prediction_text,
        "field_correct": example_correct
    })

    print(f"\nExample {index}")
    print("Expected:", expected)
    print("Predicted:", predicted)


# --------------------------------------------------
# 6. Calculate exact match percentages
# --------------------------------------------------

total = len(test_examples)

print("\n" + "=" * 55)
print("BASE MODEL EVALUATION RESULTS")
print("=" * 55)

metrics = {}

for field in FIELDS:

    accuracy = (correct[field] / total) * 100

    metrics[field] = {
        "correct": correct[field],
        "total": total,
        "exact_match_percentage": accuracy
    }

    print(
        f"{field}: {correct[field]}/{total} "
        f"({accuracy:.2f}%)"
    )

overall_correct = sum(correct.values())
overall_total = total * len(FIELDS)

overall_accuracy = (
    overall_correct / overall_total
) * 100

print("-" * 55)
print(
    f"Overall field accuracy: "
    f"{overall_correct}/{overall_total} "
    f"({overall_accuracy:.2f}%)"
)


# --------------------------------------------------
# 7. Save results
# --------------------------------------------------

final_results = {
    "model": MODEL_NAME,
    "evaluation_examples": total,
    "metrics": metrics,
    "overall_field_accuracy": overall_accuracy,
    "predictions": results
}

output_file = RESULTS_DIR / "base_model_results.json"

with open(output_file, "w", encoding="utf-8") as file:
    json.dump(
        final_results,
        file,
        indent=4,
        ensure_ascii=False
    )

print("\nResults saved to:", output_file)
