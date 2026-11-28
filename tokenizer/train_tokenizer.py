import csv
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

from tokenizers import AddedToken
from transformers import AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CORPUS_PATH = PROJECT_ROOT / "data" / "data" / "final_philosophy_corpus_clean.jsonl"

TOKENIZER_DIR = Path(__file__).resolve().parent

BASE_DIR = TOKENIZER_DIR / "qwen3_base"
CANDIDATES_FILE = TOKENIZER_DIR / "candidate_terms.csv"
APPROVED_TERMS_FILE = TOKENIZER_DIR / "philosophical_terms.txt"
OUTPUT_DIR = TOKENIZER_DIR / "qwen3_output"

MODEL_NAME = "Qwen/Qwen3-1.7B"
MIN_FREQUENCY = 30
MIN_WORD_LENGTH = 4
MAX_NEW_TOKENS = 2000
STRICT_WHITELIST = False

WORD_PATTERN = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*", flags=re.UNICODE)

STOP_WORDS = {
    "about", "above", "after", "again", "against", "also", "although", "always",
    "among", "another", "because", "been", "before", "being", "between", "both",
    "cannot", "could", "does", "doing", "during", "each", "either", "else",
    "every", "from", "further", "have", "having", "here", "however", "inasmuch",
    "into", "itself", "just", "least", "less", "like", "many", "merely", "more",
    "most", "much", "must", "neither", "nevertheless", "none", "nor", "not",
    "only", "other", "otherwise", "over", "perhaps", "rather", "same", "shall",
    "should", "since", "some", "such", "than", "that", "their", "them", "then",
    "there", "therefore", "these", "they", "this", "those", "though", "through",
    "thus", "together", "under", "until", "upon", "very", "were", "what",
    "whatever", "when", "whence", "where", "whereas", "whereby", "wherein",
    "whether", "which", "while", "whilst", "whom", "whose", "will", "with",
    "within", "without", "would", "yourself", "themselves", "himself", "herself",
    "myself", "ourselves", "hence", "thereby", "thereof", "therein", "whereof",
    "hereby", "herein", "hitherto", "moreover", "furthermore", "albeit",
}

NOISE_TERMS = {
    "england", "english", "france", "french", "germany", "german", "london",
    "paris", "italy", "italian", "greece", "greek", "rome", "roman", "europe",
    "european", "america", "american", "henry", "john", "william", "george",
    "james", "charles", "thomas", "edward", "richard", "robert", "louis",
    "mary", "anne", "king", "queen", "lord", "sir", "mrs", "chapter", "section",
    "volume", "page", "pages", "edition", "published", "press", "university",
}


def normalize_text(text):
    return unicodedata.normalize("NFKC", text)


def load_base_tokenizer():
    if BASE_DIR.exists():
        print("Loading saved original tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(BASE_DIR, use_fast=True)
    else:
        print("Downloading original Qwen3 tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
        BASE_DIR.mkdir(parents=True, exist_ok=True)
        tokenizer.save_pretrained(BASE_DIR)

    if not tokenizer.is_fast:
        raise RuntimeError("A fast tokenizer is required.")

    print("Original vocabulary:", len(tokenizer))
    return tokenizer


def load_approved_terms():
    if not APPROVED_TERMS_FILE.exists():
        return set()

    terms = set()
    with open(APPROVED_TERMS_FILE, "r", encoding="utf-8") as file:
        for line in file:
            term = normalize_text(line).strip().lower()
            if term and not term.startswith("#") and WORD_PATTERN.fullmatch(term):
                terms.add(term)
    return terms


def extract_words():
    if not CORPUS_PATH.exists():
        raise FileNotFoundError(f"Corpus not found: {CORPUS_PATH}")

    frequencies = Counter()
    print("\nReading philosophy corpus...")

    with open(CORPUS_PATH, "r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            record = json.loads(line)
            text = normalize_text(record.get("text", "")).lower()
            frequencies.update(WORD_PATTERN.findall(text))

    print("Unique words:", len(frequencies))
    return frequencies


def is_noise(word):
    if len(word) < MIN_WORD_LENGTH:
        return True
    if word in STOP_WORDS or word in NOISE_TERMS:
        return True
    return False


def select_candidates(tokenizer, word_frequencies, approved_terms):
    candidates = []

    for word, frequency in word_frequencies.items():
        approved = word in approved_terms

        if STRICT_WHITELIST and approved_terms and not approved:
            continue

        if not approved:
            if frequency < MIN_FREQUENCY or is_noise(word):
                continue

        token_ids = tokenizer.encode(" " + word, add_special_tokens=False)
        token_count = len(token_ids)
        if token_count <= 1:
            continue

        candidates.append({
            "word": word,
            "frequency": frequency,
            "token_count": token_count,
            "approved": int(approved),
            "score": frequency * (token_count - 1),
        })

    candidates.sort(
        key=lambda item: (item["approved"], item["score"]),
        reverse=True,
    )

    print("\nTop 30 candidate terms:")
    for candidate in candidates[:30]:
        print(
            f"{candidate['word']:<25} "
            f"Frequency: {candidate['frequency']:<6} "
            f"Tokens: {candidate['token_count']:<3} "
            f"Approved: {candidate['approved']:<2} "
            f"Score: {candidate['score']}"
        )

    print("\nTotal candidates:", len(candidates))

    with open(CANDIDATES_FILE, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["word", "frequency", "token_count", "approved", "score"],
        )
        writer.writeheader()
        writer.writerows(candidates)

    print(f"Saved {len(candidates)} candidates to {CANDIDATES_FILE}")
    return candidates


def build_variants(word):
    forms = []
    for form in (word, word.capitalize()):
        for variant in (form,  form.capitalize()):
            if variant not in forms:
                forms.append(variant)
    return forms


def extend_tokenizer(tokenizer, candidates, max_new_tokens=MAX_NEW_TOKENS):
    selected_candidates = candidates[:max_new_tokens]
    new_tokens = []

    for candidate in selected_candidates:
        for variant in build_variants(candidate["word"]):
            new_tokens.append(
                AddedToken(variant, single_word=True, normalized=False)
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
    approved_terms = load_approved_terms()
    print("Approved terms loaded:", len(approved_terms))
    frequencies = extract_words()
    candidates = select_candidates(tokenizer, frequencies, approved_terms)
    extend_tokenizer(tokenizer, candidates)


if __name__ == "__main__":
    main()