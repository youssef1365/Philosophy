import pandas as pd
from pathlib import Path

KAGGLE_DIR = Path(r"C:\Users\youss\.cache\kagglehub\datasets\christopherlemke\philosophical-texts\versions\3")
HF_DIR = Path("data/The-Philosophy-Data-Project")

def inspect_csv(file_path):
    print(f"\n{'=' * 70}")
    print(f"CSV: {file_path.name}")
    print("=" * 70)

    df = pd.read_csv(file_path, nrows=5, low_memory=False)

    print("\nCOLUMNS:")
    print(df.columns.tolist())

    print("\nDATA TYPES:")
    print(df.dtypes)

    print("\nFIRST 5 ROWS:")
    print(df.to_string(index=False))

def inspect_txt(file_path):
    print(f"\n{'=' * 70}")
    print(f"TEXT FILE: {file_path.name}")
    print("=" * 70)

    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
        content = f.read(1000)

    print(content)

def main():
    inspect_csv(KAGGLE_DIR / "sentences.csv")
    inspect_csv(HF_DIR / "philosophy_data.csv")

    for file in KAGGLE_DIR.glob("*.txt"):
        inspect_txt(file)

if __name__ == "__main__":
    main()