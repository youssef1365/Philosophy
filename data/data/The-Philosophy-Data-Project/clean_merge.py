
import json
import hashlib
from pathlib import Path
from collections import Counter

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = BASE_DIR / "final_philosophy_corpus.jsonl"
OUTPUT_FILE = BASE_DIR / "final_philosophy_corpus_clean.jsonl"
DUPLICATES_FILE = BASE_DIR / "removed_duplicates.jsonl"
REPORT_FILE = BASE_DIR / "cleaning_report.txt"

# Standardize only known variants of the five original authors.
AUTHOR_MAP = {
    "david hume": "Hume",
    "hume": "Hume",
    "friedrich nietzsche": "Nietzsche",
    "nietzsche": "Nietzsche",
    "immanuel kant": "Kant",
    "kant": "Kant",
    "plato": "Plato",
    "aristotle": "Aristotle",
}

def normalize_text(text):
    return " ".join(text.casefold().split())


if not INPUT_FILE.exists():
    raise FileNotFoundError(INPUT_FILE)

seen = {}
authors = Counter()
record_types = Counter()

total = 0
kept = 0
removed = 0
invalid = 0



with (
    open(INPUT_FILE, "r", encoding="utf-8") as source,
    open(OUTPUT_FILE, "w", encoding="utf-8") as output,
    open(DUPLICATES_FILE, "w", encoding="utf-8") as duplicates
):

    for line in source:

        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            invalid += 1
            continue

        total += 1

        text = record.get("text")

        if not isinstance(text, str) or not text.strip():
            invalid += 1
            continue

        # Standardize author aliases.
        author = record.get("author")

        if isinstance(author, str):
            key = author.strip().casefold()
            record["author"] = AUTHOR_MAP.get(key, author.strip())

        # Detect exact duplicates after whitespace/case normalization.
        normalized = normalize_text(text)

        digest = hashlib.sha256(
            normalized.encode("utf-8")
        ).hexdigest()

        if digest in seen:

            removed += 1

            duplicate_info = {
                "removed_record_id": record.get("record_id"),
                "kept_record_id": seen[digest],
                "text": text,
                "author": record.get("author"),
                "title": record.get("title"),
                "source_file": record.get("source_file"),
            }

            duplicates.write(
                json.dumps(duplicate_info, ensure_ascii=False) + "\n"
            )

            continue

        seen[digest] = record.get("record_id")

        output.write(
            json.dumps(record, ensure_ascii=False) + "\n"
        )

        kept += 1
        authors[record.get("author") or "Unknown"] += 1
        record_types[record.get("record_type", "Unknown")] += 1


validated = 0
validation_errors = 0

with open(OUTPUT_FILE, "r", encoding="utf-8") as file:
    for line in file:
        try:
            record = json.loads(line)

            if not isinstance(record.get("text"), str) or not record["text"].strip():
                validation_errors += 1
            else:
                validated += 1

        except json.JSONDecodeError:
            validation_errors += 1



report = [
    "CORPUS CLEANING REPORT",
    "=" * 55,
    "",
    f"Input records: {total:,}",
    f"Duplicate records removed: {removed:,}",
    f"Invalid records skipped: {invalid:,}",
    f"Output records: {kept:,}",
    "",
    "VALIDATION",
    "-" * 55,
    f"Valid output records: {validated:,}",
    f"Validation errors: {validation_errors:,}",
    f"Successful: {validation_errors == 0 and validated == kept}",
    "",
    "RECORD TYPES",
    "-" * 55,
]

for name, count in record_types.most_common():
    report.append(f"{name}: {count:,}")

report.extend([
    "",
    "AUTHORS",
    "-" * 55,
])

for name, count in authors.most_common():
    report.append(f"{name}: {count:,}")

report.extend([
    "",
    "OUTPUT FILES",
    "-" * 55,
    str(OUTPUT_FILE),
    str(DUPLICATES_FILE),
])

with open(REPORT_FILE, "w", encoding="utf-8") as file:
    file.write("\n".join(report))

print("\n".join(report))
print("\nCleaning completed.")
