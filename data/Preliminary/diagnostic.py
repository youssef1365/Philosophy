from pathlib import Path

file = Path("../data/merged/philosophical_corpus.csv")

print("File size:", file.stat().st_size, "bytes")
print("Physical lines:", sum(1 for _ in file.open(encoding="utf-8")))