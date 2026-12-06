import argparse
import json
import math
import shutil
import signal
import sys
import time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from my_model.config import QwenCPTConfig



CPT_ADAPTER_DIR = ROOT / "checkpoints" / "qwen_philosophy_lora"
TRAIN_PATH = ROOT / "data" / "sft" / "sft_philosophy_train.jsonl"
VAL_PATH = ROOT / "data" / "sft" / "sft_philosophy_val.jsonl"
OUTPUT_DIR = ROOT / "checkpoints" / "qwen_philosophy_sft_lora"
# Resume checkpoint (adapter + optimizer + progress). Overwritten each save.
RESUME_DIR = ROOT / "checkpoints" / "qwen_philosophy_sft_resume"

# training config
MAX_SEQ_LENGTH = 512

BATCH_SIZE = 1
GRAD_ACCUM_STEPS = 8

NUM_EPOCHS = 3

LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.03

MAX_GRAD_NORM = 1.0

SEED = 42

# Save a resume checkpoint every N optimizer steps (protects against crashes).
SAVE_EVERY_STEPS = 50

# Set to True by Ctrl+C; the loop finishes the current optimizer step,
# saves a checkpoint, and exits cleanly.
stop_requested = False


def handle_sigint(signum, frame):
    global stop_requested
    if stop_requested:
        # Second Ctrl+C: stop immediately (progress since last save is lost).
        raise KeyboardInterrupt
    stop_requested = True
    print(
        "\n[Ctrl+C] Stop requested. Finishing the current optimizer step, "
        "then saving a checkpoint. Press Ctrl+C again to force quit."
    )

def get_device_and_dtype():
    if torch.cuda.is_available():
        dtype = (
            torch.bfloat16
            if torch.cuda.is_bf16_supported()
            else torch.float16
        )
        return torch.device("cuda"), dtype
    if torch.backends.mps.is_available():
        return torch.device("mps"), torch.float32
    return torch.device("cpu"), torch.float32


def validate_cpt_adapter(cfg):

    config_path = CPT_ADAPTER_DIR / "adapter_config.json"

    if not CPT_ADAPTER_DIR.is_dir():
        raise FileNotFoundError(
            f"CPT adapter directory not found: {CPT_ADAPTER_DIR}"
        )

    if not config_path.is_file():
        raise FileNotFoundError(
            f"Missing adapter configuration: {config_path}"
        )

    with config_path.open("r", encoding="utf-8") as file:
        adapter_config = json.load(file)

    if adapter_config.get("base_model_name_or_path") != cfg.base_model_name:
        raise ValueError(
            "The CPT adapter was created from a different base model."
        )

    if "embed_tokens" not in adapter_config.get("modules_to_save", []):
        raise ValueError(
            "The CPT adapter does not contain the expected "
            "embed_tokens module in modules_to_save."
        )

    if adapter_config.get("ensure_weight_tying") is not True:
        raise RuntimeError(
            "The CPT adapter was saved with ensure_weight_tying=False.\n"
            "Do not start SFT with this adapter.\n"
            "Update train_cpt.py with ensure_weight_tying=True, "
            "rerun CPT, and then run SFT."
        )

    print("CPT adapter configuration validated.")
    print("Tied embedding restoration is enabled.")

def _sibling(path, suffix):
    return path.with_name(path.name + suffix)


def find_resume_checkpoint():
    old = _sibling(RESUME_DIR, "_old")
    # Recover if a previous save was interrupted between the two renames.
    if not RESUME_DIR.exists() and old.exists():
        old.rename(RESUME_DIR)

    if (
        (RESUME_DIR / "trainer_state.pt").is_file()
        and (RESUME_DIR / "adapter" / "adapter_config.json").is_file()
    ):
        return RESUME_DIR

    return None


def save_checkpoint(model, optimizer, progress):
    tmp = _sibling(RESUME_DIR, "_tmp")
    old = _sibling(RESUME_DIR, "_old")

    for path in (tmp, old):
        if path.exists():
            shutil.rmtree(path)

    (tmp / "adapter").mkdir(parents=True)

    model.save_pretrained(str(tmp / "adapter"))

    state = dict(progress)
    state["optimizer"] = optimizer.state_dict()
    state["rng_cpu"] = torch.get_rng_state()
    state["rng_cuda"] = (
        torch.cuda.get_rng_state_all()
        if torch.cuda.is_available()
        else None
    )

    torch.save(state, tmp / "trainer_state.pt")

    if RESUME_DIR.exists():
        RESUME_DIR.rename(old)

    tmp.rename(RESUME_DIR)

    if old.exists():
        shutil.rmtree(old)

    print(
        f"Resume checkpoint saved "
        f"(epoch {progress['epoch'] + 1}, "
        f"batch {progress['batches_done']}, "
        f"step {progress['global_step']})."
    )


def make_train_loader(dataset, collator, epoch, start_batch, device):
    generator = torch.Generator()
    generator.manual_seed(SEED + epoch)

    order = torch.randperm(
        len(dataset),
        generator=generator,
    ).tolist()

    order = order[start_batch * BATCH_SIZE:]

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        sampler=order,
        collate_fn=collator,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )


class PhilosophySFTDataset(Dataset):

    def __init__(self, path, tokenizer):

        self.examples = []

        if not path.is_file():
            raise FileNotFoundError(
                f"Dataset not found: {path}"
            )

        total = 0
        accepted = 0
        rejected = 0
        total_target_tokens = 0
        min_sequence_length = float("inf")
        max_sequence_length = 0
        with path.open("r", encoding="utf-8") as file:

            for line_number, line in enumerate(file, start=1):

                if not line.strip():
                    continue

                total += 1

                try:

                    record = json.loads(line)

                    messages = record["messages"]

                    if not isinstance(messages, list) or len(messages) < 2:
                        raise ValueError(
                            "Invalid messages structure."
                        )

                    if not isinstance(messages[-1], dict):
                        raise ValueError(
                            "Last message must be a dictionary."
                        )

                    if messages[-1].get("role") != "assistant":
                        raise ValueError(
                            "Last message must have role='assistant'."
                        )

                    if not isinstance(messages[-1].get("content"), str):
                        raise ValueError(
                            "Assistant content must be a string."
                        )

                    if not messages[-1]["content"].strip():
                        rejected += 1
                        continue
                    # tokenize prompt
                    prompt_messages = messages[:-1]

                    prompt_text = tokenizer.apply_chat_template(
                        prompt_messages,
                        tokenize=False,
                        add_generation_prompt=True,
                    )

                    prompt_ids = tokenizer.encode(
                        prompt_text,
                        add_special_tokens=False,
                    )
                    # tokenize full conversation
                    full_text = tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=False,
                    )

                    full_ids = tokenizer.encode(
                        full_text,
                        add_special_tokens=False,
                    )

                    prompt_length = len(prompt_ids)
                    full_length = len(full_ids)

                    if full_length > MAX_SEQ_LENGTH:
                        rejected += 1
                        continue

                    if prompt_length >= full_length:
                        rejected += 1
                        continue

                    if full_ids[:prompt_length] != prompt_ids:

                        raise ValueError(
                            "Prompt tokenization is not a prefix "
                            "of full conversation tokenization."
                        )

                    labels = (
                        [-100] * prompt_length
                        + full_ids[prompt_length:]
                    )

                    target_tokens = sum(
                        token != -100
                        for token in labels[1:]
                    )

                    if target_tokens == 0:
                        rejected += 1
                        continue

                    self.examples.append({
                        "input_ids": full_ids,
                        "labels": labels,
                    })

                    accepted += 1
                    total_target_tokens += target_tokens

                    min_sequence_length = min(
                        min_sequence_length,
                        full_length,
                    )

                    max_sequence_length = max(
                        max_sequence_length,
                        full_length,
                    )

                except Exception as exc:

                    raise ValueError(
                        f"Invalid SFT example at line {line_number}: "
                        f"{exc}"
                    ) from exc

        if not self.examples:

            raise ValueError(
                f"No valid examples in {path}: "
                f"{total} read, {rejected} rejected "
                f"(maximum length: {MAX_SEQ_LENGTH}, "
                "or empty assistant target)."
            )

        print(f"\nDataset: {path.name}")
        print(f"Total examples:       {total:,}")
        print(f"Accepted examples:    {accepted:,}")
        print(f"Rejected examples:    {rejected:,}")
        print(f"Supervised tokens:    {total_target_tokens:,}")
        print(f"Shortest sequence:    {min_sequence_length}")
        print(f"Longest sequence:     {max_sequence_length}")

    def __len__(self):

        return len(self.examples)

    def __getitem__(self, index):

        return self.examples[index]


class SFTCollator:

    def __init__(self, tokenizer):

        if tokenizer.pad_token_id is None:
            raise ValueError("Tokenizer has no padding token.")

        self.pad_token_id = tokenizer.pad_token_id

    def __call__(self, examples):

        max_length = max(
            len(example["input_ids"])
            for example in examples
        )

        input_ids = []
        attention_masks = []
        labels = []

        for example in examples:

            padding_length = (
                max_length - len(example["input_ids"])
            )

            input_ids.append(
                example["input_ids"]
                + [self.pad_token_id] * padding_length
            )

            attention_masks.append(
                [1] * len(example["input_ids"])
                + [0] * padding_length
            )

            labels.append(
                example["labels"]
                + [-100] * padding_length
            )

        return {
            "input_ids": torch.tensor(
                input_ids,
                dtype=torch.long,
            ),
            "attention_mask": torch.tensor(
                attention_masks,
                dtype=torch.long,
            ),
            "labels": torch.tensor(
                labels,
                dtype=torch.long,
            ),
        }

def calculate_loss_sum(logits, labels):

    # Causal LM predicts token t using positions before t.
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()

    valid_tokens = (shift_labels != -100).sum()

    if valid_tokens.item() == 0:
        raise ValueError(
            "Batch contains no supervised target tokens."
        )

    loss_sum = F.cross_entropy(
        shift_logits.float().view(
            -1,
            shift_logits.size(-1),
        ),
        shift_labels.view(-1),
        ignore_index=-100,
        reduction="sum",
    )

    return loss_sum, valid_tokens


@torch.no_grad()
def evaluate(model, loader, device):

    model.eval()

    total_loss = 0.0
    total_tokens = 0

    for batch in loader:

        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        loss_sum, valid_tokens = calculate_loss_sum(
            outputs.logits,
            labels,
        )

        total_loss += loss_sum.item()
        total_tokens += valid_tokens.item()

        del outputs, loss_sum

    if total_tokens == 0:
        raise ValueError(
            "Validation dataset contains no supervised tokens."
        )

    model.train()

    return total_loss / total_tokens


def get_learning_rate(step, total_steps):

    warmup_steps = max(
        1,
        int(total_steps * WARMUP_RATIO),
    )

    if step <= warmup_steps:

        return LEARNING_RATE * step / warmup_steps

    progress = (
        (step - warmup_steps)
        / max(total_steps - warmup_steps, 1)
    )

    progress = min(progress, 1.0)

    return LEARNING_RATE * (
        0.1
        + 0.9 * 0.5 * (
            1.0 + math.cos(math.pi * progress)
        )
    )


def freeze_cpt_embeddings(model):

    frozen_parameters = 0

    for name, parameter in model.named_parameters():

        if "embed_tokens" in name:

            parameter.requires_grad = False
            frozen_parameters += parameter.numel()

    if frozen_parameters == 0:

        raise RuntimeError(
            "Could not find the CPT embedding parameters. "
            "Refusing to continue without verifying embedding preservation."
        )

    print(
        f"Frozen CPT embedding parameters: "
        f"{frozen_parameters:,}"
    )


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Ignore any existing resume checkpoint and start from scratch "
             "(it will be overwritten at the next save).",
    )
    args = parser.parse_args()

    signal.signal(signal.SIGINT, handle_sigint)

    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    cfg = QwenCPTConfig()

    device, dtype = get_device_and_dtype()

    print(f"Device: {device}")
    print(f"Dtype: {dtype}")
    validate_cpt_adapter(cfg)

    # Look for a checkpoint to resume from.
    resume_state = None
    resume_dir = None if args.fresh else find_resume_checkpoint()

    if resume_dir is not None:
        resume_state = torch.load(
            resume_dir / "trainer_state.pt",
            map_location="cpu",
            weights_only=False,
        )
        print(
            f"\nFound resume checkpoint: {resume_dir}\n"
            f"  epoch {resume_state['epoch'] + 1}, "
            f"batch {resume_state['batches_done']}, "
            f"step {resume_state['global_step']}"
        )
    elif args.fresh:
        print("\n--fresh given: ignoring any existing resume checkpoint.")

    base_tokenizer = AutoTokenizer.from_pretrained(str(ROOT / cfg.base_tokenizer_path),local_files_only=True,)
    tokenizer = AutoTokenizer.from_pretrained(str(ROOT / cfg.tokenizer_path),local_files_only=True,)

    if tokenizer.chat_template is None:

        raise ValueError(
            "The extended tokenizer has no chat template."
        )

    if tokenizer.pad_token_id is None:

        if tokenizer.eos_token_id is None:
            raise ValueError(
                "Tokenizer has neither PAD nor EOS token."
            )

        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "right"

    print(
        f"Base vocabulary: {len(base_tokenizer):,}"
    )

    print(
        f"Extended vocabulary: {len(tokenizer):,}"
    )


    print(
        f"\nLoading base model: {cfg.base_model_name}"
    )

    model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model_name,
        dtype=dtype,
        low_cpu_mem_usage=True,
    )

    model.config.use_cache = False
    if model.config.tie_word_embeddings is not True:

        raise RuntimeError(
            "The loaded base model does not report tied word embeddings. "
            "Check the checkpoint and adapter configuration."
        )

    model.resize_token_embeddings(len(tokenizer))
    if model.get_input_embeddings().weight.shape[0] != len(tokenizer):

        raise RuntimeError(
            "Model embedding size does not match tokenizer vocabulary."
        )

    # Resuming: load the adapter from the resume checkpoint (it already
    # contains the CPT weights plus the SFT progress). Fresh: load CPT adapter.
    if resume_state is not None:
        adapter_source = resume_dir / "adapter"
        print("\nLoading adapter from resume checkpoint...")
    else:
        adapter_source = CPT_ADAPTER_DIR
        print("\nLoading CPT LoRA adapter...")

    model = PeftModel.from_pretrained(
        model,
        str(adapter_source),
        is_trainable=True,
    )

    model.gradient_checkpointing_enable()

    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    model.to(device)

    model.config.use_cache = False

    model.print_trainable_parameters()

    trainable_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    if not trainable_parameters:

        raise ValueError(
            "No trainable parameters found after loading CPT adapter."
        )

    print(
        f"Total trainable parameters: "
        f"{sum(p.numel() for p in trainable_parameters):,}"
    )

    print("\nLoading SFT datasets...")

    train_dataset = PhilosophySFTDataset(
        TRAIN_PATH,
        tokenizer,
    )

    val_dataset = PhilosophySFTDataset(
        VAL_PATH,
        tokenizer,
    )

    collator = SFTCollator(tokenizer)

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collator,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    batches_per_epoch = math.ceil(
        len(train_dataset) / BATCH_SIZE
    )

    updates_per_epoch = math.ceil(
        batches_per_epoch / GRAD_ACCUM_STEPS
    )

    total_steps = updates_per_epoch * NUM_EPOCHS

    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    best_val_loss = float("inf")
    global_step = 0
    start_epoch = 0
    start_batch = 0
    resumed_loss_sum = 0.0
    resumed_target_tokens = 0

    if resume_state is not None:

        if (
            resume_state["n_train"] != len(train_dataset)
            or resume_state["total_steps"] != total_steps
        ):
            raise RuntimeError(
                "Resume checkpoint does not match the current setup "
                "(dataset size, epochs, batch size or accumulation changed). "
                "Revert the changes, or run with --fresh."
            )

        optimizer.load_state_dict(resume_state["optimizer"])

        torch.set_rng_state(resume_state["rng_cpu"].cpu())

        if (
            resume_state.get("rng_cuda") is not None
            and torch.cuda.is_available()
        ):
            torch.cuda.set_rng_state_all(
                [state.cpu() for state in resume_state["rng_cuda"]]
            )

        start_epoch = resume_state["epoch"]
        start_batch = resume_state["batches_done"]
        global_step = resume_state["global_step"]
        best_val_loss = resume_state["best_val_loss"]
        resumed_loss_sum = resume_state["epoch_loss_sum"]
        resumed_target_tokens = resume_state["epoch_target_tokens"]

        del resume_state

        if start_epoch >= NUM_EPOCHS:
            print("\nTraining was already completed. Nothing to resume.")
            print("Use --fresh to train again from scratch.")
            return

    print("\nSFT configuration:")

    print(f"Training examples: {len(train_dataset):,}")
    print(f"Validation examples: {len(val_dataset):,}")

    print(f"Epochs: {NUM_EPOCHS}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Gradient accumulation: {GRAD_ACCUM_STEPS}")

    print(
        f"Effective batch size: "
        f"{BATCH_SIZE * GRAD_ACCUM_STEPS}"
    )

    print(f"Maximum sequence length: {MAX_SEQ_LENGTH}")
    print(f"Optimizer steps: {total_steps:,}")
    print(f"Learning rate: {LEARNING_RATE}")


    print(
        f"\nStarting SFT training "
        f"(from epoch {start_epoch + 1}, step {global_step})..."
    )
    print("Press Ctrl+C at any time to save progress and stop.")

    def build_progress(epoch, batches_done, loss_sum, target_tokens):

        return {
            "epoch": epoch,
            "batches_done": batches_done,
            "global_step": global_step,
            "best_val_loss": best_val_loss,
            "epoch_loss_sum": loss_sum,
            "epoch_target_tokens": target_tokens,
            "n_train": len(train_dataset),
            "total_steps": total_steps,
        }

    for epoch in range(start_epoch, NUM_EPOCHS):

        model.train()

        epoch_start = time.time()

        if epoch == start_epoch:
            epoch_loss_sum = resumed_loss_sum
            epoch_target_tokens = resumed_target_tokens
            first_batch = start_batch
        else:
            epoch_loss_sum = 0.0
            epoch_target_tokens = 0
            first_batch = 0

        train_loader = make_train_loader(
            train_dataset,
            collator,
            epoch,
            first_batch,
            device,
        )

        batches_done = first_batch

        window = []

        for batch_index, batch in enumerate(train_loader):

            window.append(batch)

            is_accumulation_step = (
                len(window) == GRAD_ACCUM_STEPS
            )

            is_last_batch = (
                batch_index + 1 == len(train_loader)
            )

            if not is_accumulation_step and not is_last_batch:
                continue

            window_token_count = sum(
                (item["labels"][:, 1:] != -100).sum().item()
                for item in window
            )

            if window_token_count == 0:

                raise ValueError(
                    "Accumulation window contains no supervised tokens."
                )

            optimizer.zero_grad(set_to_none=True)

            for item in window:

                input_ids = item["input_ids"].to(device)
                attention_mask = item["attention_mask"].to(device)
                labels = item["labels"].to(device)

                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                )

                loss_sum, valid_tokens = calculate_loss_sum(
                    outputs.logits,
                    labels,
                )

                weighted_loss = (
                    loss_sum / window_token_count
                )

                weighted_loss.backward()

                epoch_loss_sum += loss_sum.item()
                epoch_target_tokens += valid_tokens.item()

                del outputs, loss_sum, weighted_loss

            torch.nn.utils.clip_grad_norm_(
                trainable_parameters,
                MAX_GRAD_NORM,
            )
            global_step += 1
            lr = get_learning_rate(
                global_step,
                total_steps,
            )

            for group in optimizer.param_groups:
                group["lr"] = lr

            optimizer.step()

            batches_done += len(window)
            window.clear()
            if global_step % 10 == 0:

                train_loss = (
                    epoch_loss_sum
                    / max(epoch_target_tokens, 1)
                )

                print(
                    f"Epoch {epoch + 1}/{NUM_EPOCHS} | "
                    f"Step {global_step}/{total_steps} | "
                    f"Train Loss: {train_loss:.4f} | "
                    f"LR: {lr:.2e}"
                )

            # Checkpoint at a clean optimizer-step boundary.
            if stop_requested or global_step % SAVE_EVERY_STEPS == 0:

                save_checkpoint(
                    model,
                    optimizer,
                    build_progress(
                        epoch,
                        batches_done,
                        epoch_loss_sum,
                        epoch_target_tokens,
                    ),
                )

            if stop_requested:

                print(
                    "\nTraining paused. Run the script again "
                    "to resume from this point."
                )
                return

        train_loss = (
            epoch_loss_sum
            / max(epoch_target_tokens, 1)
        )
        val_loss = evaluate(
            model,
            val_loader,
            device,
        )

        elapsed = time.time() - epoch_start

        perplexity = math.exp(
            min(val_loss, 20)
        )

        print(
            f"\nEpoch {epoch + 1}/{NUM_EPOCHS} complete | "
            f"Train Loss: {train_loss:.4f} | "
            f"Validation Loss: {val_loss:.4f} | "
            f"Perplexity: {perplexity:.2f} | "
            f"Time: {elapsed:.1f}s"
        )
        if val_loss < best_val_loss:

            best_val_loss = val_loss

            model.save_pretrained(
                str(OUTPUT_DIR)
            )

            tokenizer.save_pretrained(
                str(OUTPUT_DIR)
            )

            print(
                f"Saved new best SFT adapter: {OUTPUT_DIR}"
            )

        # Epoch boundary checkpoint: next run starts at the next epoch.
        save_checkpoint(
            model,
            optimizer,
            build_progress(epoch + 1, 0, 0.0, 0),
        )

        if stop_requested:

            print(
                "\nTraining paused. Run the script again "
                "to resume from the next epoch."
            )
            return

    print("\nSFT training complete.")
    print(
        f"Best validation loss: {best_val_loss:.4f}"
    )
    print(
        f"Best adapter: {OUTPUT_DIR}"
    )



if __name__ == "__main__":
    main()