from pathlib import Path
import pandas as pd
import re
import unicodedata
import string

data_frame = pd.read_csv("versions/3/sentences.csv")
print(data_frame.head())
print("Columns : " ,data_frame.columns)
print("Infos : ", data_frame.info())
print(data_frame.describe())
print(data_frame.isnull())
print(data_frame.isnull().sum())

file_path = Path("versions/3/plato.txt")
text1 = file_path.read_text(encoding="utf-8")

print("Characters:", len(text1))
print("Words:", len(text1.split()))
print("Lines:", len(text1.splitlines()))

paragraphs = [p.strip() for p in text1.split("\n\n") if p.strip()]
print("Total paragraphs:", len(paragraphs))
print("Replacement characters:", text1.count("\ufffd"))


text1.lower()
print("Lowercased:", text1.islower())


data_frame["sentence_lower"] = data_frame["sentence"].str.lower()
print(data_frame.head())

with open("versions/3/plato.txt", "r", encoding="utf-8") as f:
    text = f.read()

paragraphs = [
    p.strip()
    for p in text.split("\n\n")
    if p.strip()
]

print("Total paragraphs:", len(paragraphs))

for i, paragraph in enumerate(paragraphs[:5]):
    print(f"\nParagraph {i + 1}:")
    print(paragraph)

BASE_DIR = Path(__file__).resolve().parent

BOOKS = [
    "plato.txt",
    "aristotle.txt",
    "hume.txt",
    "kant.txt",
    "nietzsche.txt"
]

CSV_FILE = BASE_DIR / "sentences.csv"
OUTPUT_FILE = BASE_DIR / "sentence_source_check_improved.csv"


def normalize_text(text):
    text = unicodedata.normalize("NFKC", str(text))
    text = text.casefold()
    # normalisation
    text = text.replace("’", "'").replace("‘", "'")
    text = text.replace("“", '"').replace("”", '"')

    text = text.translate(
        str.maketrans("", "", string.punctuation)
    )

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()



book_texts = {}

for book_name in BOOKS:
    path = BASE_DIR / book_name

    if not path.exists():
        raise FileNotFoundError(path)

    text = path.read_text(encoding="utf-8-sig")
    book_texts[Path(book_name).stem] = normalize_text(text)


# Load CSV
df = pd.read_csv(CSV_FILE)

results = []

for index, row in enumerate(df.itertuples(index=False)):
    sentence = normalize_text(row.sentence)

    matched_books = [
        book
        for book, book_text in book_texts.items()
        if sentence and sentence in book_text
    ]

    results.append({
        "sentence_id": index,
        "sentence": row.sentence,
        "author": row.author,
        "matched": len(matched_books) > 0,
        "matched_books": ", ".join(matched_books),
        "match_count": len(matched_books)
    })


results_df = pd.DataFrame(results)
results_df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")

matched = results_df["matched"].sum()
unmatched = len(results_df) - matched

print("Total sentences:", len(results_df))
print("Matched:", matched)
print("Unmatched:", unmatched)
print("Match percentage:", round(matched / len(results_df) * 100, 2), "%")

print("\nMatches by book:")
print(
    results_df[results_df["matched"]]
    ["matched_books"]
    .str.split(", ")
    .explode()
    .value_counts()
)

print("\nUnmatched examples:")
print(
    results_df[~results_df["matched"]]
    [["sentence_id", "sentence", "author"]]
    .head(10)
    .to_string(index=False)
)

print("\nReport saved to:", OUTPUT_FILE)
