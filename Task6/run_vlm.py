
import json
import csv
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForVision2Seq


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).parent
IMAGE_DIR = BASE_DIR / "selected_pages"
OUTPUT_DIR = BASE_DIR / "outputs"

MARKDOWN_DIR = OUTPUT_DIR / "markdown"
QUESTION_DIR = OUTPUT_DIR / "questions"

MARKDOWN_DIR.mkdir(parents=True, exist_ok=True)
QUESTION_DIR.mkdir(parents=True, exist_ok=True)

MODEL_ID = "HuggingFaceTB/SmolVLM-500M-Instruct"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

if DEVICE == "cuda":
    DTYPE = torch.float16
else:
    DTYPE = torch.float32

print("Device:", DEVICE)

if DEVICE == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# --------------------------------------------------
# 2. PROMPTS
# --------------------------------------------------

MARKDOWN_PROMPT = """
Read this tender document page carefully.

Convert all visible content into structured Markdown.

Instructions:
- Preserve original wording.
- Preserve headings and paragraphs.
- Preserve bullet points and numbered lists.
- Convert visible tables into Markdown tables.
- Preserve amounts, dates and percentages exactly.
- Do not summarize or invent information.
- Do not output coordinates or bounding boxes.
- Mark unreadable text as [illegible].

Return only the Markdown transcription.
"""

QUESTION_PROMPT = """
Read this tender document page.

Extract the important information visible on this page.

Focus on:
- Tender reference number and bid details.
- Important dates and deadlines.
- EMD and ePBG amounts.
- Eligibility and experience requirements.
- Delivery and payment conditions.
- Required documents and certificates.

Instructions:
- Use only information visible on this page.
- Preserve exact values, dates and amounts.
- Do not guess or add outside information.
- Use short bullet points.
- If information is not visible, do not invent it.
"""


# --------------------------------------------------
# 3. LOAD MODEL
# --------------------------------------------------

print("\nLoading SmolVLM processor...")

processor = AutoProcessor.from_pretrained(MODEL_ID)

print("Loading SmolVLM model...")

model = AutoModelForVision2Seq.from_pretrained(
    MODEL_ID,
    torch_dtype=DTYPE,
    device_map="auto"
)

model.eval()

print("Model loaded successfully!")


# --------------------------------------------------
# 4. INFERENCE FUNCTION
# --------------------------------------------------

def run_inference(image_path, prompt, max_tokens):

    with Image.open(image_path) as img:
        image = img.convert("RGB")

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt}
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
            max_new_tokens=max_tokens,
            do_sample=False
        )

    if DEVICE == "cuda":
        torch.cuda.synchronize()

        peak_memory = (
            torch.cuda.max_memory_allocated() / (1024 ** 3)
        )
    else:
        peak_memory = 0.0

    elapsed = time.perf_counter() - start_time

    input_length = inputs["input_ids"].shape[-1]

    generated_tokens = outputs[0][input_length:]

    text = processor.decode(
        generated_tokens,
        skip_special_tokens=True
    ).strip()

    del image, inputs, outputs

    return text, elapsed, peak_memory


# --------------------------------------------------
# 5. FIND 20 TEST IMAGES
# --------------------------------------------------

image_paths = sorted(IMAGE_DIR.glob("*.png"))

if len(image_paths) != 20:
    raise ValueError(
        f"Expected 20 images, found {len(image_paths)}"
    )

print("\nTotal pages selected:", len(image_paths))


# --------------------------------------------------
# 6. PROCESS ALL 20 PAGES
# --------------------------------------------------

all_results = []
metrics = []

for index, image_path in enumerate(image_paths, start=1):

    print("\n" + "=" * 50)
    print(f"PAGE {index}/20: {image_path.name}")
    print("=" * 50)

    # Markdown extraction
    print("\nRunning Markdown extraction...")

    markdown, md_time, md_memory = run_inference(
        image_path,
        MARKDOWN_PROMPT,
        max_tokens=700
    )

    (MARKDOWN_DIR / f"{image_path.stem}.md").write_text(
        markdown,
        encoding="utf-8"
    )

    print("Markdown time:", round(md_time, 2), "seconds")
    print("Peak GPU memory:", round(md_memory, 2), "GB")

    # Question answering
    print("\nRunning question answering...")

    answer, qa_time, qa_memory = run_inference(
        image_path,
        QUESTION_PROMPT,
        max_tokens=250
    )

    (QUESTION_DIR / f"{image_path.stem}.txt").write_text(
        answer,
        encoding="utf-8"
    )

    print("QA time:", round(qa_time, 2), "seconds")
    print("Peak GPU memory:", round(qa_memory, 2), "GB")

    # Store results
    all_results.append({
        "image": image_path.name,
        "markdown_extraction": markdown,
        "question_answering": answer
    })

    metrics.append({
        "image": image_path.name,
        "markdown_seconds": round(md_time, 2),
        "markdown_gpu_memory_gb": round(md_memory, 2),
        "qa_seconds": round(qa_time, 2),
        "qa_gpu_memory_gb": round(qa_memory, 2)
    })

    # Save after every page
    with open(
        OUTPUT_DIR / "all_outputs.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(all_results, file, indent=4, ensure_ascii=False)

    with open(
        OUTPUT_DIR / "performance.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "image",
                "markdown_seconds",
                "markdown_gpu_memory_gb",
                "qa_seconds",
                "qa_gpu_memory_gb"
            ]
        )
        writer.writeheader()
        writer.writerows(metrics)


# --------------------------------------------------
# 7. FINAL SUMMARY
# --------------------------------------------------

avg_md_time = sum(
    item["markdown_seconds"] for item in metrics
) / len(metrics)

avg_qa_time = sum(
    item["qa_seconds"] for item in metrics
) / len(metrics)

peak_gpu = max(
    max(item["markdown_gpu_memory_gb"],
        item["qa_gpu_memory_gb"])
    for item in metrics
)

print("\n" + "=" * 50)
print("TASK 6 - FINAL RESULTS")
print("=" * 50)

print("Model:", MODEL_ID)
print("Device:", DEVICE)
print("Pages processed:", len(metrics))

print("Average Markdown time:", round(avg_md_time, 2), "seconds/page")
print("Average QA time:", round(avg_qa_time, 2), "seconds/page")
print("Peak GPU memory:", round(peak_gpu, 2), "GB")

print("\nOutputs saved in:", OUTPUT_DIR)
print("TASK 6 INFERENCE COMPLETED!")
