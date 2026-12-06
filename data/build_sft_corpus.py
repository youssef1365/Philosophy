import hashlib
import json
import random
import re
import statistics
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer


ROOT = Path(__file__).resolve().parent.parent

CORPUS_PATH = ROOT / "data" / "data" / "final_philosophy_corpus_clean.jsonl"
HF_CLEAN_CSV = (
    ROOT / "data" / "data" / "The-Philosophy-Data-Project"
    / "philosophy_data_clean.csv"
)
TOKENIZER_PATH = ROOT / "tokenizer" / "qwen3_output"

OUTPUT_DIR = ROOT / "data" / "sft"

TRAIN_FILE = OUTPUT_DIR / "sft_philosophy_train.jsonl"
VAL_FILE = OUTPUT_DIR / "sft_philosophy_val.jsonl"
TEST_FILE = OUTPUT_DIR / "sft_philosophy_test.jsonl"

REJECTED_FILE = OUTPUT_DIR / "sft_rejected.jsonl"
REVIEW_FILE = OUTPUT_DIR / "sft_manual_review.jsonl"
REPORT_FILE = OUTPUT_DIR / "sft_report.txt"

MAX_SEQ_TOKENS = 512

MIN_PASSAGE_WORDS = 45
TARGET_PASSAGE_WORDS = 160
MAX_PASSAGE_WORDS = 260

MIN_PROMPT_WORDS = 8
MIN_TARGET_WORDS = 25

NEAR_DUP_JACCARD_THRESHOLD = 0.85

SEED = 42
TOKENIZATION_BATCH_SIZE = 1000

SYSTEM_PROMPT = (
    "You are a philosophy scholar. Continue the philosophical passage "
    "using the supplied context. Maintain coherence with the argument "
    "and do not introduce claims unrelated to the passage."
)


CANDIDATE_TOPICS = {
    "consciousness", "knowledge", "epistemology", "metaphysics",
    "virtue", "morality", "ethics", "reason", "experience",
    "perception", "truth", "being", "existence", "justice",
    "freedom", "liberty", "causality", "necessity", "duty",
    "mind", "soul", "nature", "reality", "understanding",
    "imagination", "memory", "judgment", "will", "power",
    "society", "state", "law", "happiness", "good", "evil",
    "beauty", "art", "logic", "language", "meaning", "science",
    "religion", "god", "time", "space", "substance", "idea",
    "concept", "dialectic", "history",
}

BOILERPLATE_PATTERNS = [
    re.compile(r"project gutenberg", re.IGNORECASE),
    re.compile(r"transcriber'?s note", re.IGNORECASE),
    re.compile(
        r"^\s*(chapter|book|part|section|act|scene)\s+"
        r"[ivxlcdm0-9]+\.?\s*$",
        re.IGNORECASE,
    ),
    re.compile(r"^\s*[ivxlcdm]+\.?\s*$", re.IGNORECASE),
    re.compile(r"^\s*\d+\s*$"),
    re.compile(r"^\s*contents\s*$", re.IGNORECASE),
]

FOOTNOTE_RE = re.compile(
    r"\[\s*(?:pg\.?\s*)?\d+\s*\]",
    re.IGNORECASE,
)

TOPIC_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)

# A practical sentence boundary heuristic.
# It avoids splitting after punctuation unless the next character
# looks like the beginning of a sentence.
SENTENCE_SPLIT_RE = re.compile(
    r'(?<=[.!?])\s+(?=[A-ZÀ-ÖØ-ÞΑ-ΩА-Я"“‘(])'
)


def clean_text_preserve_paragraphs(text: str) -> str:

    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = FOOTNOTE_RE.sub("", text)

    paragraphs = []

    for raw_paragraph in re.split(r"\n\s*\n+", text):
        paragraph = re.sub(r"[ \t\n]+", " ", raw_paragraph).strip()

        if paragraph:
            paragraphs.append(paragraph)

    return "\n\n".join(paragraphs)


def is_corrupted_or_boilerplate(text: str) -> str | None:

    if not text or not text.strip():
        return "empty_text"

    if "\ufffd" in text:
        return "corrupted_replacement_char"

    for pattern in BOILERPLATE_PATTERNS:
        if pattern.search(text):
            return "boilerplate_or_heading"

    alpha_chars = sum(char.isalpha() for char in text)

    if alpha_chars / max(len(text), 1) < 0.55:
        return "corrupted_low_alpha_ratio"

    return None


def normalize_metadata(value: str) -> str:

    value = unicodedata.normalize("NFKC", value)
    value = value.casefold()
    value = re.sub(r"\s+", " ", value).strip()

    return value


def canonical_book_key(author: str, title: str) -> str:

    return (
        f"{normalize_metadata(author)}::"
        f"{normalize_metadata(title)}"
    )


def load_school_lookup() -> dict[tuple[str, str], str]:

    lookup = {}

    if not HF_CLEAN_CSV.exists():
        return lookup

    df = pd.read_csv(
        HF_CLEAN_CSV,
        usecols=["author", "title", "school"],
        low_memory=False,
    )

    df = df.dropna(subset=["author", "title", "school"])
    df = df.drop_duplicates(subset=["author", "title"])

    for row in df.itertuples(index=False):
        key = (
            normalize_metadata(str(row.author)),
            normalize_metadata(str(row.title)),
        )

        lookup[key] = str(row.school).strip().replace("_", " ")

    return lookup



def extract_candidate_topic(text: str) -> tuple[str | None, int]:

    words = TOPIC_WORD_RE.findall(text.casefold())

    counts = Counter(
        word for word in words
        if word in CANDIDATE_TOPICS
    )

    if not counts:
        return None, 0

    return counts.most_common(1)[0]



def split_passage_for_grounded_sft(
    text: str,
) -> tuple[str, str] | None:
    sentences = [
        sentence.strip()
        for sentence in SENTENCE_SPLIT_RE.split(text)
        if sentence.strip()
    ]

    if len(sentences) < 2:
        return None

    total_words = len(text.split())

    prefix_sentences = []
    prefix_words = 0

    target_prefix_words = max(12, int(total_words * 0.25))

    for sentence in sentences[:-1]:
        prefix_sentences.append(sentence)
        prefix_words += len(sentence.split())

        if prefix_words >= target_prefix_words:
            break

    opening = " ".join(prefix_sentences).strip()

    continuation = " ".join(
        sentences[len(prefix_sentences):]
    ).strip()

    if len(opening.split()) < MIN_PROMPT_WORDS:
        return None

    if len(continuation.split()) < MIN_TARGET_WORDS:
        return None

    if opening.casefold() == continuation.casefold():
        return None

    return opening, continuation


def build_grounded_instruction(
    author: str,
    title: str,
    school: str | None,
    opening: str,
    candidate_topic: str | None,
    topic_count: int,
    idx: int,
) -> tuple[str, bool]:
    school_note = f" ({school})" if school else ""

    if idx % 3 == 0 and candidate_topic and topic_count >= 2:
        prompt = (
            f"Continue this passage by {author}{school_note} "
            f"from {title}. The passage contains references to "
            f"{candidate_topic}. Continue coherently with the "
            f"argument:\n\n"
            f"\"{opening}\""
        )

        needs_review = True

    else:
        prompt = (
            f"Continue the following philosophical passage by "
            f"{author}{school_note} from {title}. "
            f"Preserve the coherence of the argument:\n\n"
            f"\"{opening}\""
        )

        needs_review = False

    return prompt, needs_review


def word_shingles(text: str, k: int = 5) -> set[str]:
    words = re.findall(r"\w+", text.casefold(), flags=re.UNICODE)

    if not words:
        return set()

    if len(words) < k:
        return {" ".join(words)}

    return {
        " ".join(words[i:i + k])
        for i in range(len(words) - k + 1)
    }


def jaccard_similarity(
    first: set[str],
    second: set[str],
) -> float:

    if not first or not second:
        return 0.0

    return len(first & second) / len(first | second)


def normalize_answer(text: str) -> str:
    return re.sub(r"\s+", " ", text.casefold()).strip()



def reconstruct_passages(
    school_lookup: dict[tuple[str, str], str],
    rejected_log: list[dict],
) -> dict[str, list[dict]]:

    if not CORPUS_PATH.exists():
        raise FileNotFoundError(
            f"Missing corpus file: {CORPUS_PATH}"
        )

    raw_by_doc = defaultdict(list)

    with CORPUS_PATH.open("r", encoding="utf-8") as file:

        for line_num, line in enumerate(file, start=1):

            if not line.strip():
                continue

            try:
                record = json.loads(line)

            except json.JSONDecodeError as error:
                rejected_log.append({
                    "line": line_num,
                    "reason": "malformed_json",
                    "error": str(error),
                    "text_preview": line[:120],
                })
                continue

            raw_text = record.get("text", "")

            if not isinstance(raw_text, str):
                rejected_log.append({
                    "line": line_num,
                    "reason": "text_not_string",
                })
                continue

            author = str(record.get("author") or "").strip()
            title = str(record.get("title") or "").strip()

            if (
                not author
                or author.casefold() == "unknown"
                or not title
            ):
                rejected_log.append({
                    "line": line_num,
                    "reason": "missing_or_inconsistent_metadata",
                    "author": author,
                    "title": title,
                    "text_preview": raw_text[:120],
                })
                continue

            text = clean_text_preserve_paragraphs(raw_text)

            bad_reason = is_corrupted_or_boilerplate(text)

            if bad_reason:
                rejected_log.append({
                    "line": line_num,
                    "reason": bad_reason,
                    "author": author,
                    "title": title,
                    "text_preview": text[:120],
                })
                continue

            document_id = str(
                record.get("document_id") or f"{author} - {title}"
            ).strip()

            book_key = canonical_book_key(author, title)

            school_key = (
                normalize_metadata(author),
                normalize_metadata(title),
            )

            # Include book_key in the grouping key. A reused document_id
            # must not combine different books.
            grouping_key = (document_id, book_key)

            raw_by_doc[grouping_key].append({
                "document_id": document_id,
                "book_key": book_key,
                "author": author,
                "title": title,
                "school": school_lookup.get(school_key),
                "text": text,
                "source": record.get("source", ""),
            })

    passages_by_book = defaultdict(list)

    for (document_id, book_key), items in raw_by_doc.items():

        buffer_texts = []
        buffer_words = 0

        meta = items[0]

        def flush_buffer():

            nonlocal buffer_texts, buffer_words

            if buffer_words >= MIN_PASSAGE_WORDS:

                passages_by_book[book_key].append({
                    "document_id": document_id,
                    "book_key": book_key,
                    "author": meta["author"],
                    "title": meta["title"],
                    "school": meta["school"],
                    "text": "\n\n".join(buffer_texts),
                })

            elif buffer_texts:

                rejected_log.append({
                    "reason": "passage_too_short",
                    "author": meta["author"],
                    "title": meta["title"],
                    "word_count": buffer_words,
                    "text_preview": " ".join(buffer_texts)[:120],
                })

            buffer_texts = []
            buffer_words = 0

        for item in items:

            passage_text = item["text"]
            word_count = len(passage_text.split())

            # Preserve the existing special handling for Kaggle passages.
            if (
                item["source"] == "kaggle_books"
                and word_count >= MIN_PASSAGE_WORDS
            ):

                flush_buffer()

                if word_count <= MAX_PASSAGE_WORDS:

                    passages_by_book[book_key].append({
                        "document_id": document_id,
                        "book_key": book_key,
                        "author": item["author"],
                        "title": item["title"],
                        "school": item["school"],
                        "text": passage_text,
                    })

                else:

                    rejected_log.append({
                        "reason": "passage_exceeds_max_words",
                        "author": item["author"],
                        "title": item["title"],
                        "word_count": word_count,
                        "text_preview": passage_text[:120],
                    })

                continue

            if (
                buffer_words + word_count > MAX_PASSAGE_WORDS
                and buffer_words >= MIN_PASSAGE_WORDS
            ):
                flush_buffer()

            buffer_texts.append(passage_text)
            buffer_words += word_count

            if buffer_words >= TARGET_PASSAGE_WORDS:
                flush_buffer()

        flush_buffer()

    return passages_by_book


# ---------------------------------------------------------------------
# 8. BUILD AND VALIDATE SFT EXAMPLES
# ---------------------------------------------------------------------


def build_and_validate_sft_examples(
    passages_by_book: dict[str, list[dict]],
    tokenizer,
    rejected_log: list[dict],
) -> tuple[dict[str, list[dict]], list[dict]]:
    """
    Create grounded instruction-target pairs, perform exact and
    near-duplicate detection, validate token lengths, and flag
    examples for manual review.

    Near-duplicate detection uses a per-book inverted shingle index
    to avoid comparing every passage against every previous passage.
    """

    seen_pair_hashes: set[str] = set()
    seen_answer_hashes: set[str] = set()

    # Book -> accepted passage index -> shingles
    shingles_by_book: dict[str, list[set[str]]] = defaultdict(list)

    # Book -> shingle -> accepted passage indices
    shingle_index_by_book: dict[str, dict[str, set[int]]] = defaultdict(
        lambda: defaultdict(set)
    )

    pending = []
    pending_texts = []

    for book_key, passages in passages_by_book.items():

        for idx, p in enumerate(passages):

            split_res = split_passage_for_grounded_sft(p["text"])

            if split_res is None:
                rejected_log.append({
                    "reason": "cannot_split_instruction_target",
                    "author": p["author"],
                    "title": p["title"],
                    "text_preview": p["text"][:120],
                })
                continue

            opening, continuation = split_res

            candidate_topic, topic_count = extract_candidate_topic(p["text"])

            user_prompt, needs_review = build_grounded_instruction(
                p["author"],
                p["title"],
                p["school"],
                opening,
                candidate_topic,
                topic_count,
                idx,
            )

            norm_prompt = re.sub(
                r"\s+", " ", user_prompt.casefold()
            ).strip()

            norm_answer = re.sub(
                r"\s+", " ", continuation.casefold()
            ).strip()

            # ---------------------------------------------------------
            # Exact duplicate detection
            # ---------------------------------------------------------

            pair_hash = hashlib.sha256(
                f"{norm_prompt}||{norm_answer}".encode("utf-8")
            ).hexdigest()

            if pair_hash in seen_pair_hashes:
                rejected_log.append({
                    "reason": "exact_duplicate_pair",
                    "author": p["author"],
                    "title": p["title"],
                    "text_preview": continuation[:120],
                })
                continue

            answer_hash = hashlib.sha256(
                norm_answer.encode("utf-8")
            ).hexdigest()

            if answer_hash in seen_answer_hashes:
                rejected_log.append({
                    "reason": "duplicate_answer_different_prompt",
                    "author": p["author"],
                    "title": p["title"],
                    "text_preview": continuation[:120],
                })
                continue

            # ---------------------------------------------------------
            # Near-duplicate detection using an inverted shingle index
            # ---------------------------------------------------------

            candidate_shingles = word_shingles(continuation, k=5)

            book_index = shingle_index_by_book[book_key]

            # Retrieve every accepted passage sharing at least
            # one shingle with the candidate.
            candidate_indices = set()

            for shingle in candidate_shingles:
                candidate_indices.update(
                    book_index.get(shingle, ())
                )

            # Exact Jaccard calculation on retrieved candidates.
            is_near_dup = any(
                jaccard_similarity(
                    candidate_shingles,
                    shingles_by_book[book_key][previous_idx],
                ) >= NEAR_DUP_JACCARD_THRESHOLD
                for previous_idx in candidate_indices
            )

            if is_near_dup:
                rejected_log.append({
                    "reason": "near_duplicate_answer",
                    "author": p["author"],
                    "title": p["title"],
                    "text_preview": continuation[:120],
                })
                continue

            # ---------------------------------------------------------
            # Register accepted example in duplicate indexes
            # ---------------------------------------------------------

            seen_pair_hashes.add(pair_hash)
            seen_answer_hashes.add(answer_hash)

            passage_idx = len(shingles_by_book[book_key])

            shingles_by_book[book_key].append(candidate_shingles)

            for shingle in candidate_shingles:
                shingle_index_by_book[book_key][shingle].add(
                    passage_idx
                )

            # ---------------------------------------------------------
            # Build chat messages
            # ---------------------------------------------------------

            messages = [
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT,
                },
                {
                    "role": "user",
                    "content": user_prompt,
                },
                {
                    "role": "assistant",
                    "content": continuation,
                },
            ]

            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )

            pending.append({
                "book_key": book_key,
                "document_id": p["document_id"],
                "author": p["author"],
                "title": p["title"],
                "candidate_topic": candidate_topic,
                "needs_manual_review": needs_review,
                "messages": messages,
            })

            pending_texts.append(rendered)

    # -----------------------------------------------------------------
    # Token-length validation
    # -----------------------------------------------------------------

    sft_by_book: dict[str, list[dict]] = defaultdict(list)
    manual_review_examples: list[dict] = []

    batch_size = 1000

    for i in range(0, len(pending_texts), batch_size):

        batch_texts = pending_texts[i:i + batch_size]
        batch_recs = pending[i:i + batch_size]

        encoded = tokenizer(
            batch_texts,
            add_special_tokens=False,
        )["input_ids"]

        for rec, ids in zip(batch_recs, encoded):

            token_count = len(ids)

            if token_count > MAX_SEQ_TOKENS:
                rejected_log.append({
                    "reason": "exceeds_max_seq_tokens",
                    "author": rec["author"],
                    "title": rec["title"],
                    "token_count": token_count,
                    "text_preview": rec["messages"][2]["content"][:120],
                })
                continue

            rec["token_count"] = token_count

            sft_by_book[rec["book_key"]].append(rec)

            if rec["needs_manual_review"]:
                manual_review_examples.append(rec)

    return sft_by_book, manual_review_examples

# ---------------------------------------------------------------------
# 9. BOOK-LEVEL TRAIN / VALIDATION / TEST SPLIT
# ---------------------------------------------------------------------

def split_book_keys(book_keys: list[str]) -> dict[str, set[str]]:
    """
    Split by book, not by individual example.

    For small datasets, ensure all three splits contain at least one book.
    """

    book_keys = sorted(book_keys)
    random.Random(SEED).shuffle(book_keys)

    number_of_books = len(book_keys)

    if number_of_books < 3:
        raise ValueError(
            "At least 3 books with valid SFT examples are required "
            "to create non-empty train, validation, and test splits. "
            f"Found: {number_of_books}"
        )

    train_count = max(1, int(number_of_books * 0.90))
    validation_count = max(1, int(number_of_books * 0.05))

    # Reserve at least one book for test.
    if train_count + validation_count >= number_of_books:
        train_count = number_of_books - 2
        validation_count = 1

    train_keys = set(book_keys[:train_count])

    validation_keys = set(
        book_keys[train_count:train_count + validation_count]
    )

    test_keys = set(
        book_keys[train_count + validation_count:]
    )

    return {
        "train": train_keys,
        "val": validation_keys,
        "test": test_keys,
    }


# ---------------------------------------------------------------------
# 10. SAVE DATASETS AND GENERATE REPORT
# ---------------------------------------------------------------------

def split_verify_and_save(
    sft_by_book: dict[str, list[dict]],
    rejected_log: list[dict],
    manual_review_examples: list[dict],
) -> None:

    if not sft_by_book:
        raise ValueError(
            "No valid SFT examples were generated. "
            "Check the rejection log and input corpus."
        )

    splits = split_book_keys(list(sft_by_book.keys()))

    # Verify book-level separation.
    assert splits["train"].isdisjoint(splits["val"])
    assert splits["train"].isdisjoint(splits["test"])
    assert splits["val"].isdisjoint(splits["test"])

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_files = {
        "train": TRAIN_FILE,
        "val": VAL_FILE,
        "test": TEST_FILE,
    }

    token_lengths = []
    author_counts = Counter()
    split_answer_sets = defaultdict(set)

    report_lines = [
        "=== SFT DATASET VALIDATION AND BUILD REPORT ===",
        "",
        f"Total books: {len(sft_by_book):,}",
        f"Total examples: {sum(len(v) for v in sft_by_book.values()):,}",
        "",
    ]

    for split_name, book_keys in splits.items():

        output_path = output_files[split_name]
        example_count = 0

        with output_path.open("w", encoding="utf-8") as file:

            for book_key in sorted(book_keys):

                for record in sft_by_book[book_key]:

                    file.write(
                        json.dumps(record, ensure_ascii=False) + "\n"
                    )

                    example_count += 1

                    token_lengths.append(record["token_count"])
                    author_counts[record["author"]] += 1

                    answer = normalize_answer(
                        record["messages"][2]["content"]
                    )

                    split_answer_sets[split_name].add(answer)

        line = (
            f"{split_name:<5}: {example_count:,} examples "
            f"across {len(book_keys):,} books -> {output_path}"
        )

        print(line)
        report_lines.append(line)

    # Verify exact answer separation across splits.
    train_val_overlap = (
        split_answer_sets["train"] & split_answer_sets["val"]
    )

    train_test_overlap = (
        split_answer_sets["train"] & split_answer_sets["test"]
    )

    val_test_overlap = (
        split_answer_sets["val"] & split_answer_sets["test"]
    )

    assert not train_val_overlap, "Train/validation answer leakage!"
    assert not train_test_overlap, "Train/test answer leakage!"
    assert not val_test_overlap, "Validation/test answer leakage!"

    report_lines.extend([
        "",
        "Leakage checks:",
        "  Book-level separation: PASSED",
        "  Exact answer separation: PASSED",
        "",
    ])

    # Save every rejected record.
    rejection_counts = Counter()

    with REJECTED_FILE.open("w", encoding="utf-8") as file:

        for record in rejected_log:

            file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

            rejection_counts[record["reason"]] += 1

    # Save every example flagged for review.
    with REVIEW_FILE.open("w", encoding="utf-8") as file:

        for record in manual_review_examples:

            file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

    # Token statistics.
    if token_lengths:

        sorted_lengths = sorted(token_lengths)

        p95 = sorted_lengths[
            int(0.95 * (len(sorted_lengths) - 1))
        ]

        report_lines.extend([
            "Token statistics (chat-templated):",
            f"  Min: {sorted_lengths[0]}",
            f"  Mean: {statistics.mean(token_lengths):.1f}",
            f"  P95: {p95}",
            f"  Max: {sorted_lengths[-1]}",
            "",
        ])

    report_lines.append(
        f"Rejected examples: {len(rejected_log):,}"
    )

    for reason, count in rejection_counts.most_common():
        report_lines.append(f"  {reason:<40}: {count:,}")

    report_lines.extend([
        "",
        "Top 10 authors:",
    ])

    for author, count in author_counts.most_common(10):
        report_lines.append(f"  {author:<30}: {count:,}")

    report_lines.extend([
        "",
        f"Manual review examples: {len(manual_review_examples):,}",
        f"Review file: {REVIEW_FILE}",
        f"Rejected file: {REJECTED_FILE}",
    ])

    REPORT_FILE.write_text(
        "\n".join(report_lines),
        encoding="utf-8",
    )

    print(f"\nSaved report -> {REPORT_FILE}")
    print(f"Saved rejected records -> {REJECTED_FILE}")
    print(f"Saved manual review records -> {REVIEW_FILE}")


# ---------------------------------------------------------------------
# 11. MAIN
# ---------------------------------------------------------------------

def main():

    print(f"Loading tokenizer from: {TOKENIZER_PATH}")

    if not TOKENIZER_PATH.exists():
        raise FileNotFoundError(
            f"Tokenizer directory not found: {TOKENIZER_PATH}"
        )

    tokenizer = AutoTokenizer.from_pretrained(
        str(TOKENIZER_PATH),
        local_files_only=True,
    )

    if not getattr(tokenizer, "chat_template", None):
        raise ValueError(
            "The tokenizer has no chat template. "
            "A valid Qwen chat template is required for this SFT format."
        )

    school_lookup = load_school_lookup()

    rejected_log = []

    print("\nReconstructing passages...")

    passages_by_book = reconstruct_passages(
        school_lookup,
        rejected_log,
    )

    print(
        f"Books reconstructed: {len(passages_by_book):,}"
    )

    print("\nBuilding and validating SFT examples...")

    sft_by_book, manual_review_examples = (
        build_and_validate_sft_examples(
            passages_by_book,
            tokenizer,
            rejected_log,
        )
    )

    print("\nSplitting and saving datasets...")

    split_verify_and_save(
        sft_by_book,
        rejected_log,
        manual_review_examples,
    )

    print("\nSFT dataset preparation completed.")


if __name__ == "__main__":
    main()
