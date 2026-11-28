import json
import random
import torch
from torch.utils.data import Dataset


def load_documents(corpus_path):
    documents = {}
    with open(corpus_path, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file):
            if not line.strip():
                continue
            record = json.loads(line)
            text = record.get("text", "").strip()
            if not text:
                continue
            document_id = (
                record.get("document_id")
                or record.get("book_id")
                or (
                    record.get("author", "").strip(),
                    record.get("title", "").strip()
                )
            )
            if not document_id or document_id == ("", ""):
                raise ValueError(
                    f"Missing document identity at line {line_number + 1}"
                )
            if document_id not in documents:
                documents[document_id] = []
            documents[document_id].append(text)
    return documents

def split_documents(
    documents,
    train_ratio=0.90,
    validation_ratio=0.05,
    seed=42
):
    document_ids = list(documents.keys())
    if len(document_ids) < 3:
        raise ValueError(
            "At least three distinct documents are required."
        )
    random.Random(seed).shuffle(document_ids)
    total = len(document_ids)
    train_end = int(total * train_ratio)
    validation_end = train_end + int(total * validation_ratio)
    train_ids = document_ids[:train_end]
    validation_ids = document_ids[train_end:validation_end]
    test_ids = document_ids[validation_end:]
    if not train_ids or not validation_ids or not test_ids:
        raise ValueError("One of the dataset splits is empty.")

    return (
        {key: documents[key] for key in train_ids},
        {key: documents[key] for key in validation_ids},
        {key: documents[key] for key in test_ids}
    )


class PhilosophyDataset(Dataset):

    def __init__(self, documents, tokenizer, block_size):
        self.block_size = block_size
        self.examples = []
        eos_token_id = tokenizer.eos_token_id
        for document_parts in documents.values():
            text = "\n\n".join(document_parts)
            token_ids = tokenizer.encode(
                text,
                add_special_tokens=False
            )
            if eos_token_id is not None:
                token_ids.append(eos_token_id)
            for start in range(
                0,
                len(token_ids) - block_size,
                block_size
            ):
                chunk = token_ids[start:start + block_size + 1]
                if len(chunk) != block_size + 1:
                    continue
                self.examples.append(
                    torch.tensor(chunk, dtype=torch.long)
                )

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        chunk = self.examples[index]
        input_ids = chunk[:-1]
        targets = chunk[1:]
        return input_ids, targets