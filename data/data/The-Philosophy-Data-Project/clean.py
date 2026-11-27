from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = BASE_DIR / "philosophy_data.csv"
OUTPUT_FILE = BASE_DIR / "philosophy_data_clean.csv"

# Load without mixed-type inference warnings
df = pd.read_csv(INPUT_FILE, low_memory=False)

print("Original rows:", len(df))

# Keep original text and bibliographic metadata
KEEP_COLUMNS = [
    "title",
    "author",
    "school",
    "sentence_str",
    "original_publication_date",
    "corpus_edition_date"
]

df_clean = df[KEEP_COLUMNS].copy()

# Remove missing or empty sentences
df_clean["sentence_str"] = (
    df_clean["sentence_str"]
    .astype("string")
    .str.strip()
)

df_clean = df_clean.dropna(subset=["sentence_str"])
df_clean = df_clean[df_clean["sentence_str"] != ""]

# Preserve all remaining records, including repeated sentences
df_clean.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8"
)

print("Original rows:", len(df))
print("Cleaned rows:", len(df_clean))
print("Removed rows:", len(df) - len(df_clean))
print("Remaining columns:", df_clean.columns.tolist())
print("Output:", OUTPUT_FILE)
