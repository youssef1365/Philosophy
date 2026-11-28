import json
from pathlib import Path
import pandas as pd
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent
PROCESSED_BOOKS_DIR = ROOT / "data" / "data" / "philosophical-texts" / "processed"
HF_CLEAN_CSV = ROOT / "data" / "data" / "The-Philosophy-Data-Project" / "philosophy_data_clean.csv"

OUTPUT_FILE = ROOT / "data" / "data" / "final_philosophy_corpus_clean.jsonl"

AUTHOR_MAP = {
    "plato": "Plato",
    "aristotle": "Aristotle",
    "hume": "David Hume",
    "david hume": "David Hume",
    "kant": "Immanuel Kant",
    "immanuel kant": "Immanuel Kant",
    "nietzsche": "Friedrich Nietzsche",
    "friedrich nietzsche": "Friedrich Nietzsche",
}

BOOK_METADATA = {
    "plato": ("Plato", "Collected Dialogues"),
    "aristotle": ("Aristotle", "Complete Works"),
    "hume": ("David Hume", "Philosophical Works"),
    "kant": ("Immanuel Kant", "Critiques and Writings"),
    "nietzsche": ("Friedrich Nietzsche", "Selected Works"),
}


def normalize_text(text):
    return " ".join(text.casefold().split())


def build_final_corpus():
    print(f"Building clean corpus for CPT: {OUTPUT_FILE}")
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    seen = set()
    total_records = 0
    kept_records = 0
    duplicate_records = 0

    authors_counter = Counter()
    documents_counter = Counter()

    with open(OUTPUT_FILE, "w", encoding="utf-8") as out:
        # 1. Add processed book paragraphs (Plato, Aristotle, Hume, Kant, Nietzsche)
        if PROCESSED_BOOKS_DIR.exists():
            for jsonl_file in sorted(PROCESSED_BOOKS_DIR.glob("*.jsonl")):
                book_key = jsonl_file.stem.lower()
                author_default, title_default = BOOK_METADATA.get(book_key, (book_key.title(), "Philosophy"))

                with open(jsonl_file, "r", encoding="utf-8") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        rec = json.loads(line)
                        text = rec.get("text", "").strip()
                        if not text or len(text.split()) < 3:
                            continue

                        total_records += 1
                        norm = normalize_text(text)
                        author = author_default

                        if (author, norm) in seen:
                            duplicate_records += 1
                            continue

                        seen.add((author, norm))
                        kept_records += 1
                        doc_id = f"{author} - {title_default}"

                        authors_counter[author] += 1
                        documents_counter[doc_id] += 1

                        out_record = {
                            "document_id": doc_id,
                            "book_id": book_key,
                            "author": author,
                            "title": title_default,
                            "text": text,
                            "source": "kaggle_books",
                        }
                        out.write(json.dumps(out_record, ensure_ascii=False) + "\n")

        # 2. Add Hugging Face philosophy dataset sentences
        if HF_CLEAN_CSV.exists():
            print("Reading Hugging Face clean CSV...")
            df = pd.read_csv(HF_CLEAN_CSV, low_memory=False)
            for row in df.itertuples(index=False):
                raw_text = getattr(row, "sentence_str", "")
                if not isinstance(raw_text, str) or not raw_text.strip():
                    continue

                text = raw_text.strip()
                if len(text.split()) < 3:
                    continue

                total_records += 1

                raw_author = getattr(row, "author", "Unknown")
                author_clean = str(raw_author).strip()
                author = AUTHOR_MAP.get(author_clean.lower(), author_clean.title())

                norm = normalize_text(text)
                if (author, norm) in seen:
                    duplicate_records += 1
                    continue

                seen.add((author, norm))
                kept_records += 1

                raw_title = getattr(row, "title", "Treatise")
                title = str(raw_title).strip() if pd.notna(raw_title) else "Philosophy"
                doc_id = f"{author} - {title}"

                authors_counter[author] += 1
                documents_counter[doc_id] += 1

                out_record = {
                    "document_id": doc_id,
                    "book_id": title,
                    "author": author,
                    "title": title,
                    "text": text,
                    "source": "hf_philosophy",
                }
                out.write(json.dumps(out_record, ensure_ascii=False) + "\n")

    print("\nCorpus generation complete!")
    print(f"Total processed records : {total_records:,}")
    print(f"Kept unique records     : {kept_records:,}")
    print(f"Duplicates removed      : {duplicate_records:,}")
    print(f"Distinct documents      : {len(documents_counter):,}")
    print(f"Distinct authors        : {len(authors_counter):,}")
    print(f"File size               : {OUTPUT_FILE.stat().st_size / (1024*1024):.2f} MB")
    print(f"Output path             : {OUTPUT_FILE}")

    # Also link in The-Philosophy-Data-Project directory in case any script looks there
    alt_path = ROOT / "data" / "data" / "The-Philosophy-Data-Project" / "final_philosophy_corpus_clean.jsonl"
    alt_path.unlink(missing_ok=True)
    try:
        alt_path.symlink_to(OUTPUT_FILE)
    except Exception:
        pass


if __name__ == "__main__":
    build_final_corpus()
