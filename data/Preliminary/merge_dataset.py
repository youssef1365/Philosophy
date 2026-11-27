import pandas as pd
from pathlib import Path

KAGGLE_FILE = Path(
    r"C:\Users\youss\.cache\kagglehub\datasets\christopherlemke\philosophical-texts\versions\3\sentences.csv"
)

HF_FILE = Path("../data/The-Philosophy-Data-Project/analysis result/philosophy_data.csv")

OUTPUT_DIR = Path("../data/merged")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "philosophical_corpus.csv"

kaggle = pd.read_csv(KAGGLE_FILE, low_memory=False)
huggingface = pd.read_csv(HF_FILE, low_memory=False)

merged = pd.concat(
    [kaggle, huggingface],
    ignore_index=True,
    sort=False
)

merged.to_csv(OUTPUT_FILE, index=False)

print("Merge completed successfully.")
print("Kaggle records:", len(kaggle))
print("Hugging Face records:", len(huggingface))
print("Merged records:", len(merged))
print("Total columns:", len(merged.columns))
print("Output:", OUTPUT_FILE)