
import json
from pathlib import Path
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent

TRAIN_PATH = ROOT / "data" / "sft" / "sft_philosophy_train.jsonl"

tokenizer = AutoTokenizer.from_pretrained(
    str(ROOT / "tokenizer" / "qwen3_output"),
    local_files_only=True,
)

with TRAIN_PATH.open("r", encoding="utf-8") as f:
    record = json.loads(next(line for line in f if line.strip()))

messages = record["messages"]

print("CHAT TEMPLATE:")
print(tokenizer.chat_template)

print("\nORIGINAL MESSAGES:")
print(json.dumps(messages, ensure_ascii=False, indent=2))

for name, current_messages, generation_prompt in [
    ("PROMPT", messages[:-1], True),
    ("FULL", messages, False),
]:
    result = tokenizer.apply_chat_template(
        current_messages,
        tokenize=True,
        add_generation_prompt=generation_prompt,
    )

    print(f"\n{name}:")
    print("Type:", type(result))
    print("Result:", repr(result)[:1000])

    if hasattr(result, "keys"):
        print("Keys:", list(result.keys()))

    if isinstance(result, (list, tuple)):
        print("Length:", len(result))
        print("First element:", repr(result[0])[:300])
