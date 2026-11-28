import csv
import json
import re
from collections import Counter
from pathlib import Path
from transformers import AutoTokenizer
from tokenizers import AddedToken

# config

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CORPUS_PATH = (
    PROJECT_ROOT
    / "data"
    / "data"
    / "final_philosophy_corpus_clean.jsonl"
)

TOKENIZER_DIR = Path(__file__).resolve().parent

BASE_DIR = TOKENIZER_DIR / "qwen3_base"
EXTENDED_DIR = TOKENIZER_DIR / "tokenizer"

CANDIDATES_FILE = TOKENIZER_DIR / "candidate_terms.csv"
APPROVED_TERMS_FILE = TOKENIZER_DIR / "philosophical_terms.txt"

OUTPUT_DIR = TOKENIZER_DIR / "qwen3_output"

MODEL_NAME = "Qwen/Qwen3-2B"
MIN_FREQUENCY = 30

WORD_PATTERN = re.compile(
    r"[^\W\d_]+(?:[-'][^\W\d_]+)*",
    flags=re.UNICODE
)

# original Qwen3 tokenizer
def load_base_tokenizer():

    if BASE_DIR.exists():
        print("Loading saved original tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(BASE_DIR,use_fast=True)
    else:
        print("Downloading original Qwen3 tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME,use_fast=True)
        BASE_DIR.mkdir(parents=True, exist_ok=True)
        tokenizer.save_pretrained(BASE_DIR)

    if not tokenizer.is_fast:
        raise RuntimeError("A fast tokenizer is required.")
    print("Original vocabulary:", len(tokenizer))
    return tokenizer


# loading my philosphical corpus
def extract_words():

    if not CORPUS_PATH.exists():
        raise FileNotFoundError(
            f"Corpus not found: {CORPUS_PATH}"
        )

    frequencies = Counter()
    print("\nReading philosophy corpus...")

    with open(CORPUS_PATH, "r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            record = json.loads(line)
            text = record.get("text", "")
            words = re.findall(
                r"[^\W\d_]+(?:[-'][^\W\d_]+)*",
                text.lower()
            )
            frequencies.update(
                word.lower() for word in words
            )

    print("Unique words:", len(frequencies))

    return frequencies

# retrieve the candidates in our loaded corpus

def select_candidates(tokenizer, word_frequencies):

    candidates = []
    for word, frequency in word_frequencies.items():
        if frequency < 30:
            continue
        token_ids = tokenizer.encode(
            " " + word,
            add_special_tokens=False
        )

        token_count = len(token_ids)
        if token_count <= 1:
            continue

        candidates.append({
            "word": word,
            "frequency": frequency,
            "token_count": token_count,
            "score": frequency * (token_count - 1)
        })
    candidates.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    print("\nTop 30 candidate terms:")
    for candidate in candidates[:30]:
        print(
            f"{candidate['word']:<25} "
            f"Frequency: {candidate['frequency']:<6} "
            f"Tokens: {candidate['token_count']:<3} "
            f"Score: {candidate['score']}"
        )

    print("\nTotal candidates:", len(candidates))
    candidates_file = Path(__file__).resolve().parent / "candidates.csv"

    with open(candidates_file, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["word", "frequency", "token_count", "score"]
        )
        writer.writeheader()
        writer.writerows(candidates)

    print(f"Saved {len(candidates)} candidates to {candidates_file}")
    return candidates


# add the new approved word to the tokenizer's vocabulary

def extend_tokenizer(tokenizer, candidates, max_new_tokens=2000):

    selected_candidates = candidates[:max_new_tokens]
    new_tokens = []
    for candidate in selected_candidates:

        word = candidate["word"]
        new_tokens.append(
            AddedToken(
                word,
                single_word=True,
                normalized=False
            )
        )
        new_tokens.append(
            AddedToken(
                " " + word,
                single_word=True,
                normalized=False
            )
        )

    original_size = len(tokenizer)
    added_count = tokenizer.add_tokens(new_tokens)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(OUTPUT_DIR)

    print("\nTokenizer extension complete.")
    print("Selected terms:", len(selected_candidates))
    print("Added token variants:", added_count)
    print("Original vocabulary:", original_size)
    print("Extended vocabulary:", len(tokenizer))
    print("Saved to:", OUTPUT_DIR)


def main():

    tokenizer = load_base_tokenizer()
    frequencies = extract_words()
    select_candidates(tokenizer, frequencies)
    extend_tokenizer(tokenizer, candidates=select_candidates(tokenizer, frequencies))

if __name__ == "__main__":
    main()
