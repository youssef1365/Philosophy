from pathlib import Path
from transformers import AutoTokenizer


tokenizer_dir = Path(__file__).resolve().parent
base_dir = tokenizer_dir / "qwen3_base"
extended_dir = tokenizer_dir / "qwen3_output"
original_tokenizer = AutoTokenizer.from_pretrained(base_dir,use_fast=True)
extended_tokenizer = AutoTokenizer.from_pretrained(extended_dir,use_fast=True)


print("Original vocabulary:", len(original_tokenizer))
print("Extended vocabulary:", len(extended_tokenizer))
print("Added tokens:", len(extended_tokenizer) - len(original_tokenizer))

# Test whether original vocabulary was preserved

original_vocab = original_tokenizer.get_vocab()
extended_vocab = extended_tokenizer.get_vocab()

missing_tokens = [
    token for token in original_vocab
    if token not in extended_vocab
]

print("\nOriginal vocabulary preservation:")
print("Missing original tokens:", len(missing_tokens))

# Test whether new tokens are recognized as single tokens

new_tokens = [
    token for token in extended_vocab
    if token not in original_vocab
]

recognized = 0

for token in new_tokens:
    token_ids = extended_tokenizer.encode(
        token,
        add_special_tokens=False
    )

    if len(token_ids) == 1:
        recognized += 1

print("\nNew token recognition:")
print("New tokens:", len(new_tokens))
print("Recognized as single tokens:", recognized)


# Compare tokenization before and after extension

texts = [
    "Epistemology examines the nature and limits of knowledge.",
    "Metaphysics investigates the fundamental nature of reality.",
    "The distinction between empiricism and rationalism is fundamental."
]

for text in texts:

    text = text.lower()

    original_ids = original_tokenizer.encode(
        text,
        add_special_tokens=False
    )

    extended_ids = extended_tokenizer.encode(
        text,
        add_special_tokens=False
    )

    print("\nText:", text)
    print("Original:", len(original_ids))
    print("Extended:", len(extended_ids))
    print("Saved:", len(original_ids) - len(extended_ids))


print("Original pieces:", original_tokenizer.convert_ids_to_tokens(original_ids))
print("Extended pieces:", extended_tokenizer.convert_ids_to_tokens(extended_ids))