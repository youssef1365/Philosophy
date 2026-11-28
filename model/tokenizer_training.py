import json
from pathlib import Path
import pandas as pd
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
PROCESSED_BOOKS_DIR = DATA_DIR / "data" / "philosophical-texts" / "processed"
HF_CLEAN_CSV = DATA_DIR / "data" / "The-Philosophy-Data-Project" / "philosophy_data_clean.csv"

CORPUS_TXT = DATA_DIR / "corpus_for_tokenizer.txt"
TOKENIZER_OUTPUT = BASE_DIR / "model" / "tokenizer.json"

VOCAB_SIZE = 2000
SPECIAL_TOKENS = ["<|endoftext|>", "<|pad|>", "<|unk|>"]


def build_corpus():
    """Extract plain text paragraphs and sentences into a single text file."""
    print("Extracting corpus for tokenizer...")
    total_lines = 0

    with CORPUS_TXT.open("w", encoding="utf-8") as out:
        # 1. From processed Kaggle book paragraphs
        if PROCESSED_BOOKS_DIR.exists():
            for jsonl_file in sorted(PROCESSED_BOOKS_DIR.glob("*.jsonl")):
                with jsonl_file.open("r", encoding="utf-8") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        record = json.loads(line)
                        text = record.get("text", "").strip()
                        if text:
                            out.write(text + "\n\n")
                            total_lines += 1

        # 2. From HuggingFace cleaned CSV
        if HF_CLEAN_CSV.exists():
            df = pd.read_csv(HF_CLEAN_CSV, usecols=["sentence_str"], low_memory=False)
            for sentence in df["sentence_str"].dropna():
                s = str(sentence).strip()
                if s:
                    out.write(s + "\n")
                    total_lines += 1

    print(f"Corpus generated at: {CORPUS_TXT}")
    print(f"Total text units written: {total_lines}")
    print(f"Corpus size: {CORPUS_TXT.stat().st_size / (1024 * 1024):.2f} MB")


def train_bpe_tokenizer():
    """Train a Byte-Level BPE tokenizer matching Config.vocab_size."""
    print(f"\nTraining Byte-Level BPE Tokenizer (vocab_size={VOCAB_SIZE})...")

    # Initialize a ByteLevel BPE tokenizer (like GPT-2/Qwen)
    tokenizer = Tokenizer(BPE(unk_token="<|unk|>"))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tokenizer.decoder = ByteLevelDecoder()

    trainer = BpeTrainer(
        vocab_size=VOCAB_SIZE,
        special_tokens=SPECIAL_TOKENS,
        show_progress=True,
        initial_alphabet=ByteLevel.alphabet()
    )

    tokenizer.train(files=[str(CORPUS_TXT)], trainer=trainer)

    # Save tokenizer configuration
    TOKENIZER_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(TOKENIZER_OUTPUT))
    print(f"Tokenizer saved to: {TOKENIZER_OUTPUT}")

    # Verification and sanity check
    actual_vocab_size = tokenizer.get_vocab_size()
    print(f"Actual vocabulary size: {actual_vocab_size}")

    sample_text = "The unexamined life is not worth living. - Socrates"
    encoded = tokenizer.encode(sample_text)
    decoded = tokenizer.decode(encoded.ids)

    print("\n--- Sanity Check ---")
    print(f"Sample input : '{sample_text}'")
    print(f"Tokens ({len(encoded.ids)}) : {encoded.tokens}")
    print(f"IDs          : {encoded.ids}")
    print(f"Decoded      : '{decoded}'")
    assert decoded == sample_text, "Decoded text does not match original!"
    print("Decoded matches original perfectly!")


def main():
    build_corpus()
    train_bpe_tokenizer()


if __name__ == "__main__":
    main()
