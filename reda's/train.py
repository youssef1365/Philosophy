import os
import sys
import time
import math
import argparse
from pathlib import Path
import numpy as np
import torch
from tokenizers import Tokenizer

# Add workspace to path
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from model.model import Config, GPT

# Paths
DATA_DIR = BASE_DIR / "data"
TRAIN_BIN = DATA_DIR / "train.bin"
VAL_BIN = DATA_DIR / "val.bin"
TOKENIZER_JSON = BASE_DIR / "model" / "tokenizer.json"
CHECKPOINTS_DIR = BASE_DIR / "checkpoints"


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_batch(data, batch_size, block_size, device):
    ix = np.random.randint(0, len(data) - block_size, size=batch_size)
    x = torch.stack([torch.from_numpy((data[i:i + block_size]).astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy((data[i + 1:i + 1 + block_size]).astype(np.int64)) for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, train_data, val_data, eval_iters, batch_size, block_size, device):
    out = {}
    model.eval()
    for split, data in [("train", train_data), ("val", val_data)]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(data, batch_size, block_size, device)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def main():
    parser = argparse.ArgumentParser(description="Train custom GPT on philosophical corpus")
    parser.add_argument("--max_iters", type=int, default=500, help="Number of training steps")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--lr", type=float, default=6e-4, help="Peak learning rate")
    parser.add_argument("--eval_interval", type=int, default=100, help="Evaluate every N steps")
    parser.add_argument("--eval_iters", type=int, default=20, help="Number of batches for evaluation")
    args = parser.parse_args()

    device = get_device()
    print(f"Using device: {device}")

    # Check data files
    if not TRAIN_BIN.exists() or not VAL_BIN.exists():
        raise FileNotFoundError("train.bin or val.bin not found! Run data/prepare_dataset.py first.")

    train_data = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
    val_data = np.memmap(VAL_BIN, dtype=np.uint16, mode="r")
    print(f"Train dataset: {len(train_data):,} tokens | Val dataset: {len(val_data):,} tokens")

    # Load Tokenizer
    tokenizer = Tokenizer.from_file(str(TOKENIZER_JSON))
    vocab_size = tokenizer.get_vocab_size()
    print(f"Loaded tokenizer with vocabulary size: {vocab_size}")

    # Model Configuration
    cfg = Config(
        vocab_size=vocab_size,
        block_size=256,
        n_layer=6,
        n_head=6,
        n_embd=384,
        dropout=0.1,
    )
    model = GPT(cfg).to(device)
    print(f"Initialized GPT model: {model.num_params() / 1e6:.2f}M parameters")

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-1, betas=(0.9, 0.95))

    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")

    print("\nStarting training loop...")
    t0 = time.time()

    for step in range(1, args.max_iters + 1):
        # Cosine learning rate schedule with 10% warmup
        warmup_iters = int(args.max_iters * 0.1)
        if step < warmup_iters:
            lr = args.lr * step / warmup_iters
        else:
            decay_ratio = (step - warmup_iters) / (args.max_iters - warmup_iters)
            coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
            lr = args.lr * 0.1 + coeff * (args.lr * 0.9)

        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        # Fetch batch and train step
        xb, yb = get_batch(train_data, args.batch_size, cfg.block_size, device)
        _, loss = model(xb, yb)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        # Evaluation & real-time generation probe
        if step % args.eval_interval == 0 or step == args.max_iters:
            dt = time.time() - t0
            t0 = time.time()
            losses = estimate_loss(model, train_data, val_data, args.eval_iters, args.batch_size, cfg.block_size, device)

            print(f"\nStep {step:4d}/{args.max_iters} | Train Loss: {losses['train']:.4f} | Val Loss: {losses['val']:.4f} | lr: {lr:.2e} | Time: {dt:.2f}s")

            # Checkpoint best model
            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                checkpoint_path = CHECKPOINTS_DIR / "best_model.pt"
                torch.save({
                    "step": step,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": best_val_loss,
                    "cfg": cfg,
                }, checkpoint_path)
                print(f"  --> Saved new best model checkpoint (Val Loss: {best_val_loss:.4f})")

            # Generation probe
            prompt = "The question of being is"
            prompt_ids = torch.tensor([tokenizer.encode(prompt).ids], dtype=torch.long, device=device)
            sample_ids = model.generate(prompt_ids, max_new_tokens=25, temperature=0.8, top_k=20)
            sample_text = tokenizer.decode(sample_ids[0].tolist())
            print(f"  [Sample Generation]: \"{sample_text.strip()}\"")

    print("\nTraining completed successfully!")


if __name__ == "__main__":
    main()
