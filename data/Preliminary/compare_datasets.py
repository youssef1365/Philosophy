import pandas as pd
import re
from pathlib import Path
from collections import Counter

KAGGLE_FILE = Path(r"C:\Users\youss\.cache\kagglehub\datasets\christopherlemke\philosophical-texts\versions\3\sentences.csv")
HF_FILE = Path("../data/The-Philosophy-Data-Project/analysis result/philosophy_data.csv")

def normalize(value):
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip().casefold()

def make_key(author, sentence):
    return normalize(author), normalize(sentence)

def main():
    kaggle = pd.read_csv(
        KAGGLE_FILE,
        usecols=["sentence", "author"]
    )

    kaggle_keys = [
        make_key(row.author, row.sentence)
        for row in kaggle.itertuples(index=False)
    ]

    kaggle_set = set(kaggle_keys)

    kaggle_counts = Counter(kaggle_keys)

    hf_total = 0
    hf_matched = 0
    hf_keys = Counter()

    for chunk in pd.read_csv(
        HF_FILE,
        usecols=["sentence_str", "author"],
        chunksize=100000
    ):
        for row in chunk.itertuples(index=False):
            key = make_key(row.author, row.sentence_str)

            if not key[1]:
                continue

            hf_total += 1
            hf_keys[key] += 1

            if key in kaggle_set:
                hf_matched += 1

    hf_unique = set(hf_keys)

    shared_keys = kaggle_set.intersection(hf_unique)

    print("\n========== DUPLICATE ANALYSIS ==========")

    print("\nKAGGLE")
    print("Total records:", len(kaggle))
    print("Unique author-sentence pairs:", len(kaggle_set))
    print("Repeated records:", len(kaggle) - len(kaggle_set))

    print("\nHUGGING FACE")
    print("Total non-empty records:", hf_total)
    print("Unique author-sentence pairs:", len(hf_unique))
    print("Repeated records:", hf_total - len(hf_unique))

    print("\nCROSS-DATASET OVERLAP")
    print("Shared author-sentence pairs:", len(shared_keys))
    print("HF records matching Kaggle:", hf_matched)
    print("Percentage:", round(hf_matched / hf_total * 100, 2), "%")

    print("\nOVERLAP BY AUTHOR")

    for author in sorted({key[0] for key in shared_keys}):
        count = sum(1 for key in shared_keys if key[0] == author)
        print(f"{author}: {count}")

if __name__ == "__main__":
    main()