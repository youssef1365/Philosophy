
import json
import hashlib
from pathlib import Path
from collections import Counter
from statistics import mean, median

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = BASE_DIR / "final_philosophy_corpus_clean.jsonl"
REPORT_FILE = BASE_DIR / "corpus_quality_report.txt"
DUPLICATES_FILE = BASE_DIR / "corpus_duplicates.jsonl"
REVIEW_FILE = BASE_DIR / "corpus_review.jsonl"

SHORT_LIMIT = 20
LONG_LIMIT = 10_000

# ============================================================
# COUNTERS
# ============================================================

total = 0
invalid_json = 0
empty_text = 0
short_text = 0
long_text = 0
missing_author = 0
missing_title = 0

record_types = Counter()
source_files = Counter()
authors = Counter()

character_lengths = []
word_lengths = []

# Hash -> first record ID
seen_hashes = {}

duplicate_count = 0

# ============================================================
# PROCESS CORPUS
# ============================================================

if not INPUT_FILE.exists():
    raise FileNotFoundError(INPUT_FILE)

with (
    open(INPUT_FILE, "r", encoding="utf-8") as source,
    open(DUPLICATES_FILE, "w", encoding="utf-8") as duplicates,
    open(REVIEW_FILE, "w", encoding="utf-8") as review
):

    for line_number, line in enumerate(source, start=1):

        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            invalid_json += 1
            continue

        total += 1

        text = record.get("text")

        if not isinstance(text, str) or not text.strip():
            empty_text += 1
            record["review_reason"] = "empty_text"
            review.write(json.dumps(record, ensure_ascii=False) + "\n")
            continue

        cleaned = text.strip()
        char_count = len(cleaned)
        word_count = len(cleaned.split())

        character_lengths.append(char_count)
        word_lengths.append(word_count)

        if char_count < SHORT_LIMIT:
            short_text += 1
            record["review_reason"] = "very_short_text"
            review.write(json.dumps(record, ensure_ascii=False) + "\n")

        if char_count > LONG_LIMIT:
            long_text += 1
            record["review_reason"] = "unusually_long_text"
            review.write(json.dumps(record, ensure_ascii=False) + "\n")

        # Metadata checks
        if not record.get("author"):
            missing_author += 1

        if not record.get("title"):
            missing_title += 1

        # Group statistics
        record_types[record.get("record_type", "Unknown")] += 1
        source_files[record.get("source_file", "Unknown")] += 1
        authors[record.get("author") or "Unknown"] += 1

        # Exact duplicate check after whitespace and case normalization
        normalized = " ".join(cleaned.casefold().split())
        digest = hashlib.sha256(
            normalized.encode("utf-8")
        ).hexdigest()

        if digest in seen_hashes:
            duplicate_count += 1

            duplicate_record = {
                "record_id": record.get("record_id"),
                "duplicate_of": seen_hashes[digest],
                "text": cleaned,
                "author": record.get("author"),
                "title": record.get("title"),
                "source_file": record.get("source_file"),
            }

            duplicates.write(
                json.dumps(duplicate_record, ensure_ascii=False) + "\n"
            )
        else:
            seen_hashes[digest] = record.get("record_id")

        if total % 50_000 == 0:
            print(f"Processed {total:,} records...")

# ============================================================
# STATISTICS
# ============================================================

character_lengths.sort()
word_lengths.sort()

def percentile(values, p):
    if not values:
        return 0

    index = round((len(values) - 1) * p)
    return values[index]


def section(title, counter):
    lines = [title, "-" * 50]

    for name, count in counter.most_common():
        lines.append(f"{name}: {count:,}")

    return lines


report = [
    "PHILOSOPHICAL CORPUS QUALITY REPORT",
    "=" * 55,
    "",
    "GENERAL VALIDATION",
    "-" * 50,
    f"Records processed: {total:,}",
    f"Invalid JSON records: {invalid_json:,}",
    f"Empty text records: {empty_text:,}",
    f"Exact duplicate records: {duplicate_count:,}",
    "",
    "TEXT LENGTH",
    "-" * 50,
    f"Very short texts (< {SHORT_LIMIT} characters): {short_text:,}",
    f"Long texts (> {LONG_LIMIT} characters): {long_text:,}",
    f"Average characters: {mean(character_lengths):,.2f}" if character_lengths else "Average characters: 0",
    f"Median characters: {median(character_lengths):,.2f}" if character_lengths else "Median characters: 0",
    f"95th percentile characters: {percentile(character_lengths, 0.95):,}",
    f"Maximum characters: {max(character_lengths, default=0):,}",
    f"Average words: {mean(word_lengths):,.2f}" if word_lengths else "Average words: 0",
    f"Median words: {median(word_lengths):,.2f}" if word_lengths else "Median words: 0",
    f"95th percentile words: {percentile(word_lengths, 0.95):,}",
    "",
    "MISSING METADATA",
    "-" * 50,
    f"Missing author: {missing_author:,}",
    f"Missing title: {missing_title:,}",
    "",
]

report += section("RECORD TYPES", record_types)
report += [""]
report += section("SOURCE FILES", source_files)
report += [""]
report += section("AUTHORS", authors)

report += [
    "",
    "OUTPUT FILES",
    "-" * 50,
    str(REPORT_FILE),
    str(DUPLICATES_FILE),
    str(REVIEW_FILE),
]

with open(REPORT_FILE, "w", encoding="utf-8") as file:
    file.write("\n".join(report))

print("\n" + "\n".join(report))
print("\nQuality audit completed.")
