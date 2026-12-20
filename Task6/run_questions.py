
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForVision2Seq


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).parent

IMAGE_DIR = BASE_DIR / "selected_pages"
OUTPUT_DIR = BASE_DIR / "outputs" / "questions"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_ID = "HuggingFaceTB/SmolVLM-500M-Instruct"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32


# --------------------------------------------------
# 2. Question to ask the model
# --------------------------------------------------

QUESTION = (
    "What important tender-related information is "
    "explicitly visible on this page?"
)

PROMPT = f"""
Answer the following question based only on the
information visible in the provided tender document page.

Question: {QUESTION}

Instructions:
- Identify the important information visible on this page.
- Include exact reference numbers, dates, amounts and names
  wherever they are visible.
- If a value is not visible, clearly mention that it is
  not available on this page.
- Do not guess or invent information.
- Give the answer in clear bullet points.
- Keep the answer concise and relevant.

Provide only the answer. Do not repeat the question.
"""


# --------------------------------------------------
# 3. Load model
# --------------------------------------------------

print("Device:", DEVICE)
print("Loading SmolVLM model...")

processor = AutoProcessor.from_pretrained(MODEL_ID)

model = AutoModelForVision2Seq.from_pretrained(
    MODEL_ID,
    torch_dtype=DTYPE,
    device_map="auto"
)

model.eval()

print("Model loaded successfully!")


# --------------------------------------------------
# 4. Inference function
# --------------------------------------------------

def answer_question(image_path):

    with Image.open(image_path) as img:
        image = img.convert("RGB")

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": PROMPT}
            ]
        }
    ]

    chat_prompt = processor.apply_chat_template(
        messages,
        add_generation_prompt=True
    )

    if DEVICE == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    start_time = time.perf_counter()

    inputs = processor(
        text=chat_prompt,
        images=[image],
        return_tensors="pt"
    ).to(DEVICE)

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=250,
            do_sample=False
        )

    if DEVICE == "cuda":
        torch.cuda.synchronize()
        peak_memory = (
            torch.cuda.max_memory_allocated() / (1024 ** 3)
        )
    else:
        peak_memory = 0.0

    elapsed_time = time.perf_counter() - start_time

    input_length = inputs["input_ids"].shape[-1]

    generated_tokens = outputs[0][input_length:]

    answer = processor.decode(
        generated_tokens,
        skip_special_tokens=True
    ).strip()

    del image, inputs, outputs

    return answer, elapsed_time, peak_memory


# --------------------------------------------------
# 5. Process all 20 pages
# --------------------------------------------------

image_paths = sorted(IMAGE_DIR.glob("*.png"))

if len(image_paths) != 20:
    raise ValueError(
        f"Expected 20 images, but found {len(image_paths)}"
    )

times = []
peak_memory_values = []

print("\nStarting question-answer inference...\n")

for index, image_path in enumerate(image_paths, start=1):

    print(f"[{index}/20] Processing: {image_path.name}")

    answer, elapsed, peak_memory = answer_question(image_path)

    # Save question and answer together
    output_file = OUTPUT_DIR / f"{image_path.stem}.txt"

    with open(output_file, "w", encoding="utf-8") as file:
        file.write(f"Image: {image_path.name}\n\n")
        file.write(f"Question:\n{QUESTION}\n\n")
        file.write(f"Answer:\n{answer}\n\n")
        file.write(f"Inference Time: {elapsed:.2f} seconds\n")
        file.write(f"Peak GPU Memory: {peak_memory:.2f} GB\n")

    times.append(elapsed)
    peak_memory_values.append(peak_memory)

    print("Answer:", answer)
    print(f"Time: {elapsed:.2f} seconds")
    print(f"Peak GPU Memory: {peak_memory:.2f} GB")
    print("-" * 60)


# --------------------------------------------------
# 6. Final performance summary
# --------------------------------------------------

print("\n========== PERFORMANCE SUMMARY ==========")

print("Total images processed:", len(image_paths))
print(f"Average time per page: {sum(times) / len(times):.2f} seconds")
print(f"Total inference time: {sum(times):.2f} seconds")
print(f"Maximum GPU memory: {max(peak_memory_values):.2f} GB")

print("\nQuestion-answer files saved in:")
print(OUTPUT_DIR)
    