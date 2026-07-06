import re
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel


BASE_MODEL = "unsloth/Qwen2.5-3B-Instruct-bnb-4bit"
ADAPTER_PATH = "model/ticketmind_lora"


print("Loading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(ADAPTER_PATH)


print("Loading base model...")

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    device_map="auto",
    torch_dtype="auto"
)


print("Loading LoRA adapter...")

model = PeftModel.from_pretrained(
    base_model,
    ADAPTER_PATH
)

model.eval()


def generate_response(query):

    prompt = f"""### Instruction:
You are a customer support assistant. Analyze the customer query, identify its category and intent, and generate an appropriate support response.

### Customer Query:
{query}

### Response:
"""

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    ).to(model.device)

    with torch.no_grad():

        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=False
        )

    generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]

    generated_text = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    )

    return parse_response(generated_text)


def parse_response(text):

    category_match = re.search(r"Category:\s*(.+)", text)
    intent_match = re.search(r"Intent:\s*(.+)", text)

    response_match = re.search(
        r"Support Response:\s*(.*)",
        text,
        re.DOTALL
    )

    return {
        "category": (
            category_match.group(1).strip()
            if category_match else "UNKNOWN"
        ),

        "intent": (
            intent_match.group(1).strip()
            if intent_match else "UNKNOWN"
        ),

        "support_response": (
            response_match.group(1).strip()
            if response_match else generated_text
        )
    }