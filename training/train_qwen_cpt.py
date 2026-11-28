import math
import os
import sys
import time
from pathlib import Path

# expandable_segments requires Linux CUDA VMM; Windows WDDM raises "Failed to create GPU mapping"
if sys.platform != "win32":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from torch.utils.data import DataLoader
from transformers import Adafactor, AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

from my_model.config import QwenCPTConfig
from training.dataset import load_documents, split_documents, PhilosophyDataset

CORPUS_PATH = ROOT / "data" / "data" / "final_philosophy_corpus_clean.jsonl"
OUTPUT_DIR = ROOT / "checkpoints" / "qwen_philosophy_lora"


def get_device_and_dtype():
    if torch.cuda.is_available():
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.device("cuda"), dtype
    if torch.backends.mps.is_available():
        return torch.device("mps"), torch.bfloat16
    return torch.device("cpu"), torch.float32


def initialize_new_token_embeddings(model, base_tokenizer, extended_tokenizer):
    """Initialize newly added philosophical tokens with the mean of their base subword embeddings."""
    base_vocab = base_tokenizer.get_vocab()
    extended_vocab = extended_tokenizer.get_vocab()
    new_tokens = [tok for tok in extended_vocab if tok not in base_vocab]

    if not new_tokens:
        print("No new tokens to initialize.")
        return

    input_emb = model.get_input_embeddings().weight.data
    output_emb = model.get_output_embeddings().weight.data
    tied = input_emb.data_ptr() == output_emb.data_ptr()

    initialized = 0
    for token in new_tokens:
        new_id = extended_vocab[token]
        sub_ids = base_tokenizer.encode(token, add_special_tokens=False)
        if sub_ids:
            input_emb[new_id] = input_emb[sub_ids].mean(dim=0)
            if not tied:
                output_emb[new_id] = output_emb[sub_ids].mean(dim=0)
            initialized += 1

    print(f"Smart-initialized {initialized}/{len(new_tokens)} new token embeddings from base subwords.")


@torch.no_grad()
def evaluate(model, loader, device, max_batches=30):
    model.eval()
    total_loss = 0.0
    count = 0
    for i, (input_ids, targets) in enumerate(loader):
        if i >= max_batches:
            break
        input_ids = input_ids.to(device)
        targets = targets.to(device)
        outputs = model(input_ids=input_ids, labels=targets)
        total_loss += outputs.loss.item()
        count += 1
    model.train()
    return total_loss / max(count, 1)


def main():
    cfg = QwenCPTConfig()
    device, dtype = get_device_and_dtype()
    print(f"Device: {device} | Dtype: {dtype}")

    if not CORPUS_PATH.is_file():
        raise FileNotFoundError(f"Corpus not found: {CORPUS_PATH}")

    base_tokenizer = AutoTokenizer.from_pretrained(str(ROOT / cfg.base_tokenizer_path), local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(str(ROOT / cfg.tokenizer_path), local_files_only=True)
    print(f"Loaded extended tokenizer: {len(tokenizer)} tokens (base: {len(base_tokenizer)})")

    print(f"Loading pretrained base model: {cfg.base_model_name}...")
    model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model_name,
        dtype=dtype,
    )
    model.config.use_cache = False
    model.resize_token_embeddings(len(tokenizer))
    initialize_new_token_embeddings(model, base_tokenizer, tokenizer)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    lora_config = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=cfg.target_modules,
        modules_to_save=cfg.modules_to_save,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    model.to(device)

    print("Loading and chunking philosophy corpus...")
    documents = load_documents(CORPUS_PATH)
    train_docs, val_docs, _ = split_documents(documents, train_ratio=0.90, validation_ratio=0.05, seed=42)

    train_dataset = PhilosophyDataset(train_docs, tokenizer, cfg.block_size)
    val_dataset = PhilosophyDataset(val_docs, tokenizer, cfg.block_size)
    print(f"Train chunks: {len(train_dataset):,} | Val chunks: {len(val_dataset):,}")

    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=0)

    grad_accum_steps = 16
    max_steps = 400
    eval_interval = 50
    peak_lr = 1e-4

    optimizer = Adafactor(
        model.parameters(),
        lr=peak_lr,
        relative_step=False,
        scale_parameter=False,
        warmup_init=False,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")

    print("\nStarting Qwen LoRA Continued Pretraining (CPT)...")
    model.train()
    optimizer.zero_grad(set_to_none=True)

    opt_step = 0
    accum_loss = 0.0
    t0 = time.time()

    for micro_step, (input_ids, targets) in enumerate(train_loader, start=1):
        input_ids = input_ids.to(device)
        targets = targets.to(device)

        outputs = model(input_ids=input_ids, labels=targets)
        loss = outputs.loss / grad_accum_steps
        loss.backward()
        accum_loss += loss.item()

        if micro_step % grad_accum_steps == 0:
            opt_step += 1
            # Cosine LR with 10% warmup
            warmup = int(max_steps * 0.1)
            if opt_step < warmup:
                lr = peak_lr * opt_step / max(warmup, 1)
            else:
                progress = (opt_step - warmup) / max(max_steps - warmup, 1)
                lr = peak_lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * progress)))
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            if opt_step % 10 == 0:
                dt = time.time() - t0
                t0 = time.time()
                print(f"Step {opt_step:4d}/{max_steps} | Train Loss: {accum_loss:.4f} | LR: {lr:.2e} | {dt:.1f}s")

            accum_loss = 0.0

            if opt_step % eval_interval == 0 or opt_step >= max_steps:
                val_loss = evaluate(model, val_loader, device)
                print(f"  [Eval @ Step {opt_step}] Val Loss: {val_loss:.4f} | Perplexity: {math.exp(min(val_loss, 20)):.2f}")
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    model.save_pretrained(str(OUTPUT_DIR))
                    tokenizer.save_pretrained(str(OUTPUT_DIR))
                    print(f"  --> Saved best LoRA checkpoint to {OUTPUT_DIR}")

            if opt_step >= max_steps:
                break

    print("\nQwen CPT training complete!")


if __name__ == "__main__":
    main()
