from pathlib import Path
import json
import re
import pandas as pd



BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "processed"

BOOKS = [
    "plato.txt",
    "aristotle.txt",
    "hume.txt",
    "kant.txt",
    "nietzsche.txt"
]



def preprocess_book(file_path):

    original_text = file_path.read_text(encoding="utf-8-sig")

    # normalisation
    text = original_text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")
    text = text.replace("\ufeff", "")
    # paragraph building
    raw_paragraphs = re.split(r"\n[ \t]*\n+", text)

    paragraphs = [
        re.sub(r"\n+", " ", p).strip()
        for p in raw_paragraphs
        if p.strip()
    ]

    # statistics
    total_characters = sum(len(p) for p in paragraphs)
    total_words = sum(len(p.split()) for p in paragraphs)

    report = {
        "book": file_path.stem,
        "paragraph_count": len(paragraphs),
        "character_count": total_characters,
        "word_count": total_words,
        "replacement_characters": text.count("\ufffd"),
        "empty_paragraphs_removed": len(raw_paragraphs) - len(paragraphs)
    }

    output_file = OUTPUT_DIR / f"{file_path.stem}.jsonl"

    with output_file.open("w", encoding="utf-8") as f:

        for paragraph_id, paragraph in enumerate(paragraphs):

            record = {
                "book": file_path.stem,
                "author": None,  # Fill from known book metadata
                "paragraph_id": paragraph_id,
                "text": paragraph,
                "word_count": len(paragraph.split()),
                "character_count": len(paragraph)
            }

            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    return report

# process all books in main

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    reports = []

    for book_name in BOOKS:

        file_path = BASE_DIR / book_name

        if not file_path.exists():
            print(f"WARNING: Missing file: {file_path}")
            continue

        report = preprocess_book(file_path)
        reports.append(report)

        print(f"\nProcessed: {book_name}")
        print(f"Paragraphs: {report['paragraph_count']}")
        print(f"Words: {report['word_count']}")
        print(f"Characters: {report['character_count']}")

    report_df = pd.DataFrame(reports)

    report_df.to_csv(
        OUTPUT_DIR / "processing_report.csv",
        index=False
    )

    print(report_df.to_string(index=False))


if __name__ == "__main__":
    main()
