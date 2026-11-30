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
HF_CLEAN_CSV = ROOT / "data" / "data" / "The-Philosophy-Data-Project" / "philosophy_data_clean.csv"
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

SYSTEM_PROMPT = (
    "You are an insightful philosophy scholar. Continue and elaborate philosophical "
    "arguments clearly and rigorously, staying faithful to the author's conceptual style."
)

# Candidate topic keywords (used strictly as candidate metadata, never as semantic ground truth)
CANDIDATE_TOPICS = {
    "consciousness", "knowledge", "epistemology", "metaphysics", "virtue",
    "morality", "ethics", "reason", "experience", "perception", "truth",
    "being", "existence", "justice", "freedom", "liberty", "causality",
    "necessity", "duty", "mind", "soul", "nature", "reality", "understanding",
    "imagination", "memory", "judgment", "will", "power", "society",
    "state", "law", "happiness", "good", "evil", "beauty", "art",
    "logic", "language", "meaning", "science", "religion", "god", "time",
    "space", "substance", "idea", "concept", "dialectic", "history",
}

BOILERPLATE_PATTERNS = [
    re.compile(r"project gutenberg", re.IGNORECASE),
    re.compile(r"transcriber'?s note", re.IGNORECASE),
    re.compile(r"^\s*(chapter|book|part|section|act|scene)\s+[ivxlcdm0-9]+\.?\s*$", re.IGNORECASE),
    re.compile(r"^\s*[ivxlcdm]+\.?\s*$", re.IGNORECASE),
    re.compile(r"^\s*\d+\s*$"),
    re.compile(r"^\s*contents\s*$", re.IGNORECASE),
]

FOOTNOTE_RE = re.compile(r"\[\s*(?:pg\.?\s*)?\d+\s*\]", re.IGNORECASE)
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'‘“(])")
TOPIC_WORD_RE = re.compile(r"[a-z]+")


def clean_text_preserve_paragraphs(text: str) -> str:
    """Apply NFKC normalization and normalize horizontal spaces while preserving paragraph breaks."""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = FOOTNOTE_RE.sub("", text)

    cleaned_paragraphs = []
    for raw_para in re.split(r"\n\s*\n+", text):
        # Collapse single line-wraps and repeated spaces within each paragraph
        para = re.sub(r"[ \t\n]+", " ", raw_para).strip()
        if para:
            cleaned_paragraphs.append(para)

    return "\n\n".join(cleaned_paragraphs)


def is_corrupted_or_boilerplate(text: str) -> str | None:
    """Return a rejection reason if text is empty, corrupted, or boilerplate; else None."""
    if not text or not text.strip():
        return "empty_text"
    if "\ufffd" in text:
        return "corrupted_replacement_char"
    for pattern in BOILERPLATE_PATTERNS:
        if pattern.search(text):
            return "boilerplate_or_heading"
    alpha_chars = sum(1 for c in text if c.isalpha())
    if len(text) > 0 and (alpha_chars / len(text)) < 0.55:
        return "corrupted_low_alpha_ratio"
    return None


def canonical_book_key(author: str, title: str) -> str:
    """Create a canonical book-level identifier to prevent cross-split leakage."""
    norm_author = re.sub(r"\s+", " ", author.casefold()).strip()
    norm_title = re.sub(r"[^a-z0-9]+", " ", title.casefold()).strip()
    return f"{norm_author}::{norm_title}"


def load_school_lookup() -> dict[tuple[str, str], str]:
    """Build (author_lower, title_lower) -> school mapping from HF metadata if available."""
    lookup: dict[tuple[str, str], str] = {}
    if not HF_CLEAN_CSV.exists():
        return lookup

    df = pd.read_csv(HF_CLEAN_CSV, usecols=["author", "title", "school"], low_memory=False)
    df = df.dropna(subset=["author", "title", "school"]).drop_duplicates(subset=["author", "title"])
    for row in df.itertuples(index=False):
        key = (str(row.author).strip().lower(), str(row.title).strip().lower())
        lookup[key] = str(row.school).strip().replace("_", " ")
    return lookup


def extract_candidate_topic(text: str) -> tuple[str | None, int]:
    """Extract a candidate topic keyword and its frequency (heuristic only, not semantic truth)."""
    counts = Counter(w for w in TOPIC_WORD_RE.findall(text.lower()) if w in CANDIDATE_TOPICS)
    if not counts:
        return None, 0
    return counts.most_common(1)[0]


def split_passage_for_grounded_sft(text: str) -> tuple[str, str] | None:
    """
    Split a passage into (opening_context, continuation) on a sentence boundary
    so the instruction and target genuinely correspond without hallucinating answers.
    """
    sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(text) if s.strip()]
    if len(sentences) < 2:
        return None

    total_words = len(text.split())
    prefix_sents = []
    prefix_words = 0

    for sent in sentences[:-1]:
        prefix_sents.append(sent)
        prefix_words += len(sent.split())
        if prefix_words >= max(12, int(total_words * 0.25)):
            break

    opening = " ".join(prefix_sents).strip()
    continuation = " ".join(sentences[len(prefix_sents):]).strip()

    if len(opening.split()) < MIN_PROMPT_WORDS or len(continuation.split()) < MIN_TARGET_WORDS:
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
    """
    Build an instruction that truthfully matches the continuation target.
    Returns (user_prompt, needs_manual_review).
    """
    school_note = f" ({school})" if school else ""
    if idx % 3 == 0 and candidate_topic and topic_count >= 2:
        prompt = (
            f"Continue this passage by {author}{school_note} from {title}, "
            f"developing the discussion around {candidate_topic}:\n\n\"{opening}\""
        )
        needs_review = False
    else:
        prompt = (
            f"Continue the following philosophical argument by {author}{school_note} "
            f"from {title}:\n\n\"{opening}\""
        )
        needs_review = candidate_topic is None
    return prompt, needs_review


def word_shingles(text: str, k: int = 5) -> set[str]:
    """Generate k-word shingles for near-duplicate detection."""
    words = re.findall(r"\w+", text.casefold())
    if len(words) < k:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i:i + k]) for i in range(len(words) - k + 1)}


def jaccard_similarity(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def reconstruct_passages(
    school_lookup: dict[tuple[str, str], str],
    rejected_log: list[dict],
) -> dict[str, list[dict]]:
    """Load, clean (preserving paragraphs), validate metadata, and reconstruct passages by book."""
    if not CORPUS_PATH.exists():
        raise FileNotFoundError(f"Missing corpus file: {CORPUS_PATH}")

    raw_by_doc: dict[str, list[dict]] = defaultdict(list)

    with CORPUS_PATH.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            if not line.strip():
                continue
            rec = json.loads(line)
            raw_text = rec.get("text", "")
            author = str(rec.get("author") or "").strip()
            title = str(rec.get("title") or "").strip()

            if not author or author.lower() == "unknown" or not title:
                rejected_log.append({
                    "line": line_num,
                    "reason": "missing_or_inconsistent_metadata",
                    "author": author,
                    "title": title,
                    "text_preview": str(raw_text)[:120],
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

            doc_id = str(rec.get("document_id") or f"{author} - {title}").strip()
            book_key = canonical_book_key(author, title)

            raw_by_doc[doc_id].append({
                "book_key": book_key,
                "author": author,
                "title": title,
                "school": school_lookup.get((author.lower(), title.lower())),
                "text": text,
                "source": rec.get("source", ""),
            })

    passages_by_book: dict[str, list[dict]] = defaultdict(list)

    for doc_id, items in raw_by_doc.items():
        buffer_texts: list[str] = []
        buffer_words = 0
        meta = items[0]

        def flush_buffer():
            nonlocal buffer_texts, buffer_words
            if buffer_words >= MIN_PASSAGE_WORDS:
                passages_by_book[meta["book_key"]].append({
                    "document_id": doc_id,
                    "book_key": meta["book_key"],
                    "author": meta["author"],
                    "title": meta["title"],
                    "school": meta["school"],
                    "text": " ".join(buffer_texts),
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
            t = item["text"]
            w_count = len(t.split())

            if item["source"] == "kaggle_books" and w_count >= MIN_PASSAGE_WORDS:
                flush_buffer()
                if w_count <= MAX_PASSAGE_WORDS:
                    passages_by_book[item["book_key"]].append({
                        "document_id": doc_id,
                        "book_key": item["book_key"],
                        "author": item["author"],
                        "title": item["title"],
                        "school": item["school"],
                        "text": t,
                    })
                else:
                    rejected_log.append({
                        "reason": "passage_exceeds_max_words",
                        "author": item["author"],
                        "title": item["title"],
                        "word_count": w_count,
                        "text_preview": t[:120],
                    })
                continue

            if buffer_words + w_count > MAX_PASSAGE_WORDS and buffer_words >= MIN_PASSAGE_WORDS:
                flush_buffer()

            buffer_texts.append(t)
            buffer_words += w_count

            if buffer_words >= TARGET_PASSAGE_WORDS:
                flush_buffer()

        flush_buffer()

    return passages_by_book


def build_and_validate_sft_examples(
    passages_by_book: dict[str, list[dict]],
    tokenizer,
    rejected_log: list[dict],
) -> tuple[dict[str, list[dict]], list[dict]]:
    """
    Create grounded instruction-target pairs, deduplicate at the final example level
    (exact + near-duplicate), validate token lengths, and flag examples for manual review.
    """
    seen_pair_hashes: set[str] = set()
    seen_answer_hashes: set[str] = set()
    shingles_by_book: dict[str, list[set[str]]] = defaultdict(list)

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
                p["author"], p["title"], p["school"], opening, candidate_topic, topic_count, idx
            )

            norm_prompt = re.sub(r"\s+", " ", user_prompt.casefold()).strip()
            norm_answer = re.sub(r"\s+", " ", continuation.casefold()).strip()

            pair_hash = hashlib.sha256(f"{norm_prompt}||{norm_answer}".encode("utf-8")).hexdigest()
            if pair_hash in seen_pair_hashes:
                rejected_log.append({
                    "reason": "exact_duplicate_pair",
                    "author": p["author"],
                    "title": p["title"],
                    "text_preview": continuation[:120],
                })
                continue

            answer_hash = hashlib.sha256(norm_answer.encode("utf-8")).hexdigest()
            if answer_hash in seen_answer_hashes:
                rejected_log.append({
                    "reason": "duplicate_answer_different_prompt",
                    "author": p["author"],
                    "title": p["title"],
                    "text_preview": continuation[:120],
                })
                continue

            # Near-duplicate check against accepted answers in the same book
            cand_shingles = word_shingles(continuation, k=5)
            is_near_dup = any(
                jaccard_similarity(cand_shingles, prev) >= NEAR_DUP_JACCARD_THRESHOLD
                for prev in shingles_by_book[book_key][-50:]
            )
            if is_near_dup:
                rejected_log.append({
                    "reason": "near_duplicate_answer",
                    "author": p["author"],
                    "title": p["title"],
                    "text_preview": continuation[:120],
                })
                continue

            seen_pair_hashes.add(pair_hash)
            seen_answer_hashes.add(answer_hash)
            shingles_by_book[book_key].append(cand_shingles)

            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": continuation},
            ]
            rendered = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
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

    sft_by_book: dict[str, list[dict]] = defaultdict(list)
    manual_review_examples: list[dict] = []

    batch_size = 1000
    for i in range(0, len(pending_texts), batch_size):
        batch_texts = pending_texts[i:i + batch_size]
        batch_recs = pending[i:i + batch_size]
        encoded = tokenizer(batch_texts, add_special_tokens=False)["input_ids"]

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
            if rec["needs_manual_review"] and len(manual_review_examples) < 50:
                manual_review_examples.append(rec)

    return sft_by_book, manual_review_examples


def split_verify_and_save(
    sft_by_book: dict[str, list[dict]],
    rejected_log: list[dict],
    manual_review_examples: list[dict],
) -> None:
    """Split strictly by canonical book_key, verify zero leakage, and save outputs + report."""
    book_keys = sorted(sft_by_book.keys())
    random.Random(SEED).shuffle(book_keys)

    n = len(book_keys)
    train_end = int(n * 0.90)
    val_end = train_end + max(1, int(n * 0.05))

    splits = {
        "train": (set(book_keys[:train_end]), TRAIN_FILE),
        "val": (set(book_keys[train_end:val_end]), VAL_FILE),
        "test": (set(book_keys[val_end:]), TEST_FILE),
    }

    # Explicit leakage verification
    assert splits["train"][0].isdisjoint(splits["val"][0]), "Leakage between train and val books!"
    assert splits["train"][0].isdisjoint(splits["test"][0]), "Leakage between train and test books!"
    assert splits["val"][0].isdisjoint(splits["test"][0]), "Leakage between val and test books!"

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    token_lengths = []
    author_counts = Counter()
    split_answer_sets: dict[str, set[str]] = defaultdict(set)
    report_lines = ["=== SFT DATASET VALIDATION & BUILD REPORT ==="]

    for split_name, (keys, out_path) in splits.items():
        count = 0
        with out_path.open("w", encoding="utf-8") as f:
            for bk in sorted(keys):
                for rec in sft_by_doc_list(sft_by_book[bk]):
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    count += 1
                    token_lengths.append(rec["token_count"])
                    author_counts[rec["author"]] += 1
                    ans_norm = re.sub(r"\s+", " ", rec["messages"][2]["content"].casefold()).strip()
                    split_answer_sets[split_name].add(ans_norm)
        line = f"{split_name:<5}: {count:,} examples across {len(keys)} books -> {out_path}"
        print(line)
        report_lines.append(line)

    # Cross-split answer overlap check
    tv_overlap = len(split_answer_sets["train"] & split_answer_sets["val"])
    tt_overlap = len(split_answer_sets["train"] & split_answer_sets["test"])
    vt_overlap = len(split_answer_sets["val"] & split_answer_sets["test"])
    assert tv_overlap == 0 and tt_overlap == 0 and vt_overlap == 0, "Cross-split answer leakage detected!"
    report_lines.append("Leakage Check: PASSED (0 overlapping books and 0 overlapping answers across splits)")

    # Save rejected examples
    rejection_counts = Counter()
    with REJECTED_FILE.open("w", encoding="utf-8") as rf:
        for r in rejected_log:
            rf.write(json.dumps(r, ensure_ascii=False) + "\n")
            rejection_counts[r["reason"]] += 1

    # Save manual review sample
    with REVIEW_FILE.open("w", encoding="utf-8") as mf:
        for m in manual_review_examples:
            mf.write(json.dumps(m, ensure_ascii=False) + "\n")

    if token_lengths:
        sorted_lens = sorted(token_lengths)
        p95 = sorted_lens[int(0.95 * (len(sorted_lens) - 1))]
        report_lines.extend([
            "\nToken Statistics (chat-templated):",
            f"  Min : {sorted_lens[0]}",
            f"  Mean: {statistics.mean(sorted_lens):.1f}",
            f"  P95 : {p95}",
            f"  Max : {sorted_lens[-1]}",
        ])

    report_lines.append(f"\nRejected Examples ({len(rejected_log):,} total -> {REJECTED_FILE}):")
    for reason, cnt in rejection_counts.most_common():
        report_lines.append(f"  {reason:<35}: {cnt:,}")

    report_lines.append("\nTop 10 Authors:")
    for author, cnt in author_counts.most_common(10):
        report_lines.append(f"  {author:<25}: {cnt:,}")

    report_lines.append(f"\nManual Review Sample: {len(manual_review_examples)} flagged examples -> {REVIEW_FILE}")

    REPORT_FILE.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"Saved report -> {REPORT_FILE}")


def sft_by_doc_list(records: list[dict]) -> list[dict]:
    return records


def main():
    print(f"Loading tokenizer from {TOKENIZER_PATH}...")
    tokenizer = AutoTokenizer.from_pretrained(str(TOKENIZER_PATH), local_files_only=True)
    school_lookup = load_school_lookup()
    rejected_log: list[dict] = []

    passages_by_book = reconstruct_passages(school_lookup, rejected_log)
    sft_by_book, manual_review_examples = build_and_validate_sft_examples(
        passages_by_book, tokenizer, rejected_log
    )
    split_verify_and_save(sft_by_book, rejected_log, manual_review_examples)


if __name__ == "__main__":
    main()
