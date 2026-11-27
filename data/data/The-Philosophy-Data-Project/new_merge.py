import csv
import json
import re
from pathlib import Path
from collections import Counter


BASE_DIR = Path(__file__).resolve().parent

UNMATCHED_FILE = BASE_DIR / "analysis result/candidate_text_unmatched.csv"
OTHER_AUTHORS_FILE = BASE_DIR / "analysis result/other_authors.csv"

# Support both possible spellings of the book directory.
BOOKS_DIR_OPTIONS = [
    BASE_DIR.parent / "philosphical-texts" / "versions" / "3",
    BASE_DIR.parent / "philosophical-texts" / "versions" / "3",
]

BOOKS_DIR = next(
    (path for path in BOOKS_DIR_OPTIONS if path.exists()),
    None
)

OUTPUT_FILE = BASE_DIR / "final_philosophy_corpus.jsonl"
REPORT_FILE = BASE_DIR / "corpus_build_report.txt"

BOOKS = {
    "plato.txt": "Plato",
    "aristotle.txt": "Aristotle",
    "hume.txt": "David Hume",
    "kant.txt": "Immanuel Kant",
    "nietzsche.txt": "Friedrich Nietzsche",
}

# ============================================================
# 2. VALIDATE INPUT FILES
# ============================================================

required_files = [
    UNMATCHED_FILE,
    OTHER_AUTHORS_FILE,
]

for file in required_files:
    if not file.exists():
        raise FileNotFoundError(f"Missing input file: {file}")

if BOOKS_DIR is None:
    raise FileNotFoundError(
        "Could not find the original books directory.\n"
        "Expected it beside The-Philosophy-Data-Project:\n"
        "philosphical-texts/versions/3"
    )

for filename in BOOKS:
    if not (BOOKS_DIR / filename).exists():
        raise FileNotFoundError(
            f"Missing original book: {BOOKS_DIR / filename}"
        )

print("All input files found.")
print("Books directory:", BOOKS_DIR)

# ============================================================
# 3. HELPERS
# ============================================================

def clean_value(value):
    if value is None:
        return None

    value = str(value).strip()

    if not value or value.lower() in {"nan", "none", "null"}:
        return None

    return value


def split_paragraphs(text):
    text = text.replace("\ufeff", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    paragraphs = re.split(r"\n\s*\n+", text)

    result = []

    for paragraph in paragraphs:
        # Join lines that were wrapped inside a paragraph.
        paragraph = " ".join(
            line.strip()
            for line in paragraph.splitlines()
            if line.strip()
        )

        if paragraph:
            result.append(paragraph)

    return result


def read_original_book(path):
    with open(path, "r", encoding="utf-8-sig") as file:
        return file.read()


def make_sentence_record(row, source_file, record_type):
    text = clean_value(row.get("sentence_str"))

    if text is None:
        return None

    return {
        "text": text,
        "title": clean_value(row.get("title")),
        "author": clean_value(row.get("author")),
        "school": clean_value(row.get("school")),
        "original_publication_date": clean_value(
            row.get("original_publication_date")
        ),
        "corpus_edition_date": clean_value(
            row.get("corpus_edition_date")
        ),
        "record_type": record_type,
        "source_dataset": "The-Philosophy-Data-Project",
        "source_file": source_file,
    }


# ============================================================
# 4. BUILD THE JSONL CORPUS
# ============================================================

total_records = 0
book_counts = Counter()
dataset_counts = Counter()
author_counts = Counter()

with open(OUTPUT_FILE, "w", encoding="utf-8") as output:

    # --------------------------------------------------------
    # A. Add the five original books as paragraphs
    # --------------------------------------------------------

    print("\nProcessing original books...")

    for filename, author in BOOKS.items():

        book_path = BOOKS_DIR / filename
        raw_text = read_original_book(book_path)
        paragraphs = split_paragraphs(raw_text)

        title = Path(filename).stem.replace("_", " ").title()

        for paragraph in paragraphs:

            record = {
                "text": paragraph,
                "title": title,
                "author": author,
                "school": None,
                "original_publication_date": None,
                "corpus_edition_date": None,
                "record_type": "original_book_paragraph",
                "source_dataset": "Original philosophical books",
                "source_file": filename,
            }

            record["record_id"] = f"record_{total_records + 1:06d}"

            output.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

            total_records += 1
            book_counts[filename] += 1
            author_counts[author] += 1

        print(f"{filename}: {len(paragraphs):,} paragraphs")

    # --------------------------------------------------------
    # B. Add unmatched sentences from the five authors
    # --------------------------------------------------------

    print("\nAdding unmatched candidate sentences...")

    unmatched_count = 0

    with open(
        UNMATCHED_FILE,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        if "sentence_str" not in (reader.fieldnames or []):
            raise ValueError(
                "sentence_str column not found in candidate_text_unmatched.csv"
            )

        for row in reader:

            record = make_sentence_record(
                row,
                source_file="candidate_text_unmatched.csv",
                record_type="unmatched_candidate_sentence"
            )

            if record is None:
                continue

            record["record_id"] = f"record_{total_records + 1:06d}"

            output.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

            total_records += 1
            unmatched_count += 1

            author_counts[record["author"] or "Unknown"] += 1

    dataset_counts["unmatched_candidates"] = unmatched_count

    print(f"Unmatched sentences added: {unmatched_count:,}")

    # --------------------------------------------------------
    # C. Add sentences from the other authors
    # --------------------------------------------------------

    print("\nAdding sentences from other authors...")

    other_count = 0

    with open(
        OTHER_AUTHORS_FILE,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        if "sentence_str" not in (reader.fieldnames or []):
            raise ValueError(
                "sentence_str column not found in other_authors.csv"
            )

        for row in reader:

            record = make_sentence_record(
                row,
                source_file="other_authors.csv",
                record_type="other_author_sentence"
            )

            if record is None:
                continue

            record["record_id"] = f"record_{total_records + 1:06d}"

            output.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

            total_records += 1
            other_count += 1

            author_counts[record["author"] or "Unknown"] += 1

    dataset_counts["other_authors"] = other_count

    print(f"Other-author sentences added: {other_count:,}")

# ============================================================
# 5. VALIDATE THE OUTPUT
# ============================================================

print("\nValidating generated JSONL...")

validated_records = 0
invalid_records = 0

with open(OUTPUT_FILE, "r", encoding="utf-8") as file:

    for line in file:
        try:
            record = json.loads(line)

            if not record.get("text"):
                invalid_records += 1
            else:
                validated_records += 1

        except json.JSONDecodeError:
            invalid_records += 1

# ============================================================
# 6. GENERATE REPORT
# ============================================================

report = [
    "FINAL PHILOSOPHICAL CORPUS BUILD REPORT",
    "=" * 50,
    "",
    f"Output file: {OUTPUT_FILE}",
    f"Original books directory: {BOOKS_DIR}",
    "",
    "RECORD COUNTS",
    "-" * 50,
    f"Original book paragraphs: {sum(book_counts.values()):,}",
    f"Unmatched candidate sentences: {unmatched_count:,}",
    f"Other-author sentences: {other_count:,}",
    f"Total records written: {total_records:,}",
    "",
    "VALIDATION",
    "-" * 50,
    f"Valid records: {validated_records:,}",
    f"Invalid records: {invalid_records:,}",
    f"Validation successful: {invalid_records == 0}",
    "",
    "ORIGINAL BOOK PARAGRAPHS",
    "-" * 50,
]

for filename, count in book_counts.items():
    report.append(f"{filename}: {count:,}")

report.extend([
    "",
    "OUTPUT STRUCTURE",
    "-" * 50,
    "Each JSONL record contains:",
    "record_id",
    "text",
    "title",
    "author",
    "school",
    "original_publication_date",
    "corpus_edition_date",
    "record_type",
    "source_dataset",
    "source_file",
])

with open(REPORT_FILE, "w", encoding="utf-8") as file:
    file.write("\n".join(report))

print("\n" + "\n".join(report))

print("\nCorpus build completed.")
