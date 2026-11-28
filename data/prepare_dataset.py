import numpy as np
from pathlib import Path
from tokenizers import Tokenizer

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CORPUS_TXT = DATA_DIR / "corpus_for_tokenizer.txt"
TOKENIZER_JSON = BASE_DIR / "model" / "tokenizer.json"

TRAIN_BIN = DATA_DIR / "train.bin"
VAL_BIN = DATA_DIR / "val.bin"


def tokenize_corpus():
    print(f"Loading tokenizer from: {TOKENIZER_JSON}")
    tokenizer = Tokenizer.from_file(str(TOKENIZER_JSON))

    print(f"Reading corpus lines from: {CORPUS_TXT}")
    with CORPUS_TXT.open("r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    print(f"Total lines to encode: {len(lines):,}")
    print("Tokenizing using multi-threaded batch encoding...")
    
    batch_size = 10000
    all_token_ids = []
    
    for i in range(0, len(lines), batch_size):
        batch = lines[i:i + batch_size]
        encoded_batch = tokenizer.encode_batch(batch)
        for enc in encoded_batch:
            all_token_ids.extend(enc.ids)
            # Add separator token if needed
        if (i // batch_size) % 5 == 0 or i + batch_size >= len(lines):
            print(f"  Processed {min(i + batch_size, len(lines)):,}/{len(lines):,} lines ({len(all_token_ids):,} tokens)...")

    ids = np.array(all_token_ids, dtype=np.uint16)
    total_tokens = len(ids)
    print(f"\nTotal tokens: {total_tokens:,}")

    # 90% train, 10% validation
    split_idx = int(total_tokens * 0.9)
    train_ids = ids[:split_idx]
    val_ids = ids[split_idx:]

    print(f"Train tokens: {len(train_ids):,} ({len(train_ids)/total_tokens*100:.1f}%)")
    print(f"Val tokens  : {len(val_ids):,} ({len(val_ids)/total_tokens*100:.1f}%)")

    train_ids.tofile(TRAIN_BIN)
    val_ids.tofile(VAL_BIN)

    print(f"Saved: {TRAIN_BIN} ({TRAIN_BIN.stat().st_size / (1024*1024):.2f} MB)")
    print(f"Saved: {VAL_BIN} ({VAL_BIN.stat().st_size / (1024*1024):.2f} MB)")


if __name__ == "__main__":
    tokenize_corpus()
