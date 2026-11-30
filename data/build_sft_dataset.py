import json
import random
import re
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
REPORT_FILE = OUTPUT_DIR / "sft_report.txt"

MAX_SEQ_TOKENS = 512
MIN_PASSAGE_WORDS = 35
TARGET_PASSAGE_WORDS = 160
MAX_PASSAGE_WORDS = 260
SEED = 42

SYSTEM_PROMPT = (
    "You are an insightful philosophy scholar. Answer questions clearly and rigorously, "
    "grounding your explanations in philosophical concepts, arguments, and traditions."
)

# Core philosophical concepts used to anchor user prompts to passage content
PHILOSOPHY_TOPICS = [
    "consciousness", "knowledge", "epistemology", "metaphysics", "virtue",
    "morality", "ethics", "reason", "experience", "perception", "truth",
    "being", "existence", "justice", "freedom", "liberty", "causality",
    "necessity", "duty", "mind", "soul", "nature", "reality", "understanding",
    "imagination", "memory", "judgment", "will", "power", "society",
    "state", "law", "happiness", "good", "evil", "beauty", "art",
    "logic", "language", "meaning", "science", "religion", "god", "time",
    "space", "substance", "idea", "concept", "dialectic", "history",
]

BOILERPLATE_PATTERNS = [
    re.compile(r"project gutenberg", re.IGNORECASE),
    re.compile(r"transcriber'?s note", re.IGNORECASE),
    re.compile(r"^\s*(chapter|book|part|section|act|scene)\s+[ivxlcdm0-9]+\.?\s*$", re.IGNORECASE),
    re.compile(r"^\s*[ivxlcdm]+\.?\s*$", re.IGNORECASE),
    re.compile(r"^\s*\d+\s*$"),
    re.compile(r"^\s*contents\s*$", re.IGNORECASE),
]

FOOTNOTE_RE = re.compile(r"\[\s*(?:pg\.?\s*)?\d+\s*\]", re.IGNORECASE)
WHITESPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Apply NFKC normalization, strip footnote markers, and collapse whitespace."""
    text = unicodedata.normalize("NFKC", text)
    text = FOOTNOTE_RE.sub("", text)
    text = WHITESPACE_RE.sub(" ", text).strip()
    return text


def is_boilerplate(text: str) -> bool:
    """Return True if text is Gutenberg boilerplate, heading, or too short."""
    if not text:
        return True
    for pattern in BOILERPLATE_PATTERNS:
        if pattern.search(text):
            return True
    return False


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


PHILOSOPHY_TOPIC_SET = set(PHILOSOPHY_TOPICS)
TOPIC_WORD_RE = re.compile(r"[a-z]+")


def extract_topic(text: str) -> str:
    """Find the most prominent philosophical concept mentioned in the passage."""
    counts = Counter(w for w in TOPIC_WORD_RE.findall(text.lower()) if w in PHILOSOPHY_TOPIC_SET)
    if not counts:
        return "this philosophical question"
    return counts.most_common(1)[0][0]


def build_prompt(author: str, title: str, school: str | None, topic: str, idx: int) -> str:
    """Generate a varied, natural instruction prompt grounded in metadata and topic."""
    templates = [
        f"How does {author} analyze {topic} in {title}?",
        f"Explain {author}'s philosophical view on {topic}.",
        f"What argument does {author} present regarding {topic} in {title}?",
        f"Discuss the concept of {topic} from {author}'s perspective.",
    ]
    if school:
        templates.append(
            f"From the standpoint of {school} philosophy ({author}), how is {topic} understood?"
        )
    return templates[idx % len(templates)]


def reconstruct_passages(school_lookup: dict[tuple[str, str], str]) -> dict[str, list[dict]]:
    """Load, clean, deduplicate, and group sentences into coherent passages per document."""
    if not CORPUS_PATH.exists():
        raise FileNotFoundError(f"Missing corpus file: {CORPUS_PATH}")

    raw_by_doc: dict[str, list[dict]] = defaultdict(list)
    seen_hashes: set[tuple[str, str]] = set()
    skipped_boilerplate = 0
    skipped_duplicates = 0

    with CORPUS_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            text = clean_text(rec.get("text", ""))
            if is_boilerplate(text):
                skipped_boilerplate += 1
                continue

            author = str(rec.get("author", "Unknown")).strip()
            title = str(rec.get("title", "Philosophy")).strip()
            doc_id = str(rec.get("document_id") or f"{author} - {title}").strip()
            source = rec.get("source", "")

            dedup_key = (author.lower(), text.lower())
            if dedup_key in seen_hashes:
                skipped_duplicates += 1
                continue
            seen_hashes.add(dedup_key)

            raw_by_doc[doc_id].append({
                "author": author,
                "title": title,
                "school": school_lookup.get((author.lower(), title.lower())),
                "text": text,
                "source": source,
            })

    passages_by_doc: dict[str, list[dict]] = defaultdict(list)

    for doc_id, items in raw_by_doc.items():
        buffer_texts: list[str] = []
        buffer_words = 0
        meta = items[0]

        def flush_buffer():
            nonlocal buffer_texts, buffer_words
            if buffer_words >= MIN_PASSAGE_WORDS:
                passages_by_doc[doc_id].append({
                    "document_id": doc_id,
                    "author": meta["author"],
                    "title": meta["title"],
                    "school": meta["school"],
                    "text": " ".join(buffer_texts),
                })
            buffer_texts = []
            buffer_words = 0

        for item in items:
            t = item["text"]
            w_count = len(t.split())

            # Long single paragraphs (e.g. from Kaggle books) stand on their own
            if item["source"] == "kaggle_books" and w_count >= MIN_PASSAGE_WORDS:
                flush_buffer()
                if w_count <= MAX_PASSAGE_WORDS:
                    passages_by_doc[doc_id].append({
                        "document_id": doc_id,
                        "author": item["author"],
                        "title": item["title"],
                        "school": item["school"],
                        "text": t,
                    })
                continue

            if buffer_words + w_count > MAX_PASSAGE_WORDS and buffer_words >= MIN_PASSAGE_WORDS:
                flush_buffer()

            buffer_texts.append(t)
            buffer_words += w_count

            if buffer_words >= TARGET_PASSAGE_WORDS:
                flush_buffer()

        flush_buffer()

    print(f"Cleaned boilerplate lines : {skipped_boilerplate:,}")
    print(f"Removed extra duplicates  : {skipped_duplicates:,}")
    print(f"Documents with passages   : {len(passages_by_doc):,}")
    return passages_by_doc


def format_and_filter_sft(
    passages_by_doc: dict[str, list[dict]],
    tokenizer,
) -> dict[str, list[dict]]:
    """Format passages into Qwen chat messages and drop examples exceeding MAX_SEQ_TOKENS."""
    sft_by_doc: dict[str, list[dict]] = defaultdict(list)
    dropped_too_long = 0
    total_kept = 0

    pending_records = []
    pending_texts = []

    for doc_id, passages in passages_by_doc.items():
        for idx, p in enumerate(passages):
            topic = extract_topic(p["text"])
            user_prompt = build_prompt(p["author"], p["title"], p["school"], topic, idx)
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": p["text"]},
            ]
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )
            pending_records.append((doc_id, p, topic, messages))
            pending_texts.append(rendered)

    batch_size = 1000
    for i in range(0, len(pending_texts), batch_size):
        batch_texts = pending_texts[i:i + batch_size]
        batch_recs = pending_records[i:i + batch_size]
        encoded = tokenizer(batch_texts, add_special_tokens=False)["input_ids"]

        for (doc_id, p, topic, messages), ids in zip(batch_recs, encoded):
            token_count = len(ids)
            if token_count > MAX_SEQ_TOKENS:
                dropped_too_long += 1
                continue
            sft_by_doc[doc_id].append({
                "document_id": doc_id,
                "author": p["author"],
                "title": p["title"],
                "topic": topic,
                "token_count": token_count,
                "messages": messages,
            })
            total_kept += 1

    print(f"Kept SFT examples (<= {MAX_SEQ_TOKENS} tokens): {total_kept:,}")
    print(f"Dropped too long (> {MAX_SEQ_TOKENS} tokens): {dropped_too_long:,}")
    return sft_by_doc


def split_and_save(sft_by_doc: dict[str, list[dict]]) -> None:
    """Split by document_id (90/5/5) to prevent data leakage and write JSONL outputs."""
    doc_ids = sorted(sft_by_doc.keys())
    random.Random(SEED).shuffle(doc_ids)

    n = len(doc_ids)
    train_end = int(n * 0.90)
    val_end = train_end + max(1, int(n * 0.05))

    splits = {
        "train": (doc_ids[:train_end], TRAIN_FILE),
        "val": (doc_ids[train_end:val_end], VAL_FILE),
        "test": (doc_ids[val_end:], TEST_FILE),
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    report_lines = ["=== SFT DATASET BUILD REPORT ==="]
    author_counts = Counter()

    for split_name, (ids, out_path) in splits.items():
        count = 0
        with out_path.open("w", encoding="utf-8") as f:
            for doc_id in ids:
                for rec in sft_by_doc[doc_id]:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    count += 1
                    author_counts[rec["author"]] += 1
        line = f"{split_name:<5}: {count:,} examples across {len(ids)} documents -> {out_path}"
        print(line)
        report_lines.append(line)

    report_lines.append("\nTop 10 authors in SFT dataset:")
    for author, cnt in author_counts.most_common(10):
        report_lines.append(f"  {author:<25}: {cnt:,}")

    REPORT_FILE.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"Saved report -> {REPORT_FILE}")


def main():
    print(f"Loading tokenizer from {TOKENIZER_PATH}...")
    tokenizer = AutoTokenizer.from_pretrained(str(TOKENIZER_PATH), local_files_only=True)
    school_lookup = load_school_lookup()
    passages_by_doc = reconstruct_passages(school_lookup)
    sft_by_doc = format_and_filter_sft(passages_by_doc, tokenizer)
    split_and_save(sft_by_doc)


if __name__ == "__main__":
    main()
