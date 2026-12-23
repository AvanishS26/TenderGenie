
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

print("Checking GPU...")
print("GPU:", torch.cuda.get_device_name(0))

# Configure 4-bit quantization
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True
)

print("\nLoading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

print("\nLoading model in 4-bit...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=quantization_config,
    device_map="auto",
    use_kernels=False
)

print("\nModel loaded successfully!")

# Check parameter count
total_params = sum(p.numel() for p in model.parameters())

print("Total parameters:", total_params)
print("Model device:", model.device)

# Test generation
messages = [
    {
        "role": "user",
        "content": "What is a government tender? Explain in one sentence."
    }
]

prompt = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)

inputs = tokenizer(
    prompt,
    return_tensors="pt"
).to(model.device)

print("\nGenerating response...")

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=60
    )

response = tokenizer.decode(
    outputs[0][inputs["input_ids"].shape[1]:],
    skip_special_tokens=True
)

print("\nModel response:")
print(response)

print(
    "\nPeak GPU memory:",
    round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2),
    "GB"
)
