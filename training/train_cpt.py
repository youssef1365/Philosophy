import math
import random
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from my_model.config import Config
from my_model.model import PhilosophyModel
from training.dataset import (
    load_documents,
    split_documents,
    PhilosophyDataset,
)


CORPUS_PATH = ROOT / "data" / "data" / "final_philosophy_corpus_clean.jsonl"
TOKENIZER_PATH = ROOT / "tokenizer" / "qwen3_output"

BEST_CHECKPOINT_PATH = ROOT / "philosophy_cpt_best.pth"
LAST_CHECKPOINT_PATH = ROOT / "philosophy_cpt_last.pth"

CHECKPOINT_VERSION = 2

SEED = 42

MICRO_BATCH_SIZE = 1
GRAD_ACCUM_STEPS = 64

EPOCHS = 3

LEARNING_RATE = 3e-4
MIN_LR_RATIO = 0.1
WEIGHT_DECAY = 0.1
WARMUP_RATIO = 0.03
BETAS = (0.9, 0.95)
GRAD_CLIP = 1.0

LOG_INTERVAL = 10
EVAL_INTERVAL = 200
PATIENCE = 5

RESUME = True


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def autocast_context(device, amp_dtype):
    if device.type == "cuda":
        return torch.autocast(
            device_type="cuda",
            dtype=amp_dtype,
        )

    return nullcontext()


def get_training_settings():
    return {
        "seed": SEED,
        "micro_batch_size": MICRO_BATCH_SIZE,
        "grad_accum_steps": GRAD_ACCUM_STEPS,
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "min_lr_ratio": MIN_LR_RATIO,
        "weight_decay": WEIGHT_DECAY,
        "warmup_ratio": WARMUP_RATIO,
        "betas": BETAS,
        "grad_clip": GRAD_CLIP,
    }


def get_checkpoint_state(
    model,
    optimizer,
    scheduler,
    scaler,
    config,
    global_step,
    epoch,
    next_batch,
    best_validation_loss,
    evals_without_improvement,
    training_settings,
):
    return {
        "checkpoint_version": CHECKPOINT_VERSION,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "config": asdict(config),
        "training_settings": training_settings,
        "global_step": global_step,
        "epoch": epoch,
        "next_batch": next_batch,
        "best_validation_loss": best_validation_loss,
        "evals_without_improvement": evals_without_improvement,
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_states": (
            torch.cuda.get_rng_state_all()
            if torch.cuda.is_available()
            else None
        ),
    }


def save_checkpoint(state, path):
    temporary_path = path.with_name(path.name + ".tmp")
    torch.save(state, temporary_path)
    temporary_path.replace(path)


def save_best_checkpoint(
    model,
    config,
    global_step,
    validation_loss,
):
    save_checkpoint(
        {
            "checkpoint_version": CHECKPOINT_VERSION,
            "global_step": global_step,
            "model_state_dict": model.state_dict(),
            "validation_loss": validation_loss,
            "config": asdict(config),
        },
        BEST_CHECKPOINT_PATH,
    )


@torch.no_grad()
def evaluate(
    model,
    dataloader,
    criterion,
    device,
    amp_dtype,
    max_batches=None,
):
    was_training = model.training
    model.eval()

    total_loss = 0.0
    total_tokens = 0

    for index, (input_ids, targets) in enumerate(dataloader):
        if max_batches is not None and index >= max_batches:
            break

        input_ids = input_ids.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with autocast_context(device, amp_dtype):
            logits = model(input_ids)

            loss = criterion(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
            )

        total_loss += loss.item()
        total_tokens += targets.numel()

    model.train(was_training)

    if total_tokens == 0:
        raise ValueError("Evaluation dataset contains no tokens.")

    return total_loss / total_tokens


@torch.no_grad()
def check_causality(model, config, device):
    was_training = model.training
    model.eval()

    limit = min(1000, config.vocab_size)

    input_ids = torch.randint(
        0,
        limit,
        (1, 32),
        device=device,
    )

    altered_ids = input_ids.clone()
    altered_ids[0, -1] = (altered_ids[0, -1] + 1) % limit

    output_a = model(input_ids).float()
    output_b = model(altered_ids).float()

    leakage = (
        output_a[:, :-1] - output_b[:, :-1]
    ).abs().max().item()

    model.train(was_training)

    return leakage


def create_optimizer(model):
    decay_params = []
    no_decay_params = []

    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue

        if parameter.ndim < 2 or "norm" in name.lower():
            no_decay_params.append(parameter)
        else:
            decay_params.append(parameter)

    return torch.optim.AdamW(
        [
            {
                "params": decay_params,
                "weight_decay": WEIGHT_DECAY,
            },
            {
                "params": no_decay_params,
                "weight_decay": 0.0,
            },
        ],
        lr=LEARNING_RATE,
        betas=BETAS,
    )


def create_scheduler(optimizer, total_steps):
    warmup_steps = max(
        1,
        int(total_steps * WARMUP_RATIO),
    )

    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps

        progress = (
            (step - warmup_steps)
            / max(1, total_steps - warmup_steps)
        )

        progress = min(progress, 1.0)

        cosine = 0.5 * (
            1.0 + math.cos(math.pi * progress)
        )

        return MIN_LR_RATIO + (
            1.0 - MIN_LR_RATIO
        ) * cosine

    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda,
    )


def train():
    set_seed(SEED)
    torch.set_float32_matmul_precision("high")

    config = Config()
    training_settings = get_training_settings()

    if not CORPUS_PATH.is_file():
        raise FileNotFoundError(
            f"Corpus not found: {CORPUS_PATH}"
        )

    if not TOKENIZER_PATH.is_dir():
        raise FileNotFoundError(
            f"Tokenizer directory not found: {TOKENIZER_PATH}"
        )

    tokenizer = AutoTokenizer.from_pretrained(
        str(TOKENIZER_PATH),
        local_files_only=True,
    )

    if len(tokenizer) != config.vocab_size:
        raise ValueError(
            f"Tokenizer vocabulary: {len(tokenizer)}, "
            f"model vocabulary: {config.vocab_size}"
        )

    if tokenizer.eos_token_id is None:
        print(
            "WARNING: tokenizer has no EOS token. "
            "Document boundaries will not receive EOS markers."
        )

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        amp_dtype = torch.bfloat16
        use_scaler = False
    elif device.type == "mps":
        amp_dtype = torch.bfloat16
        use_scaler = False
    else:
        amp_dtype = torch.float32
        use_scaler = False

    documents = load_documents(CORPUS_PATH)

    train_documents, validation_documents, test_documents = (
        split_documents(
            documents,
            train_ratio=0.90,
            validation_ratio=0.05,
            seed=SEED,
        )
    )

    train_dataset = PhilosophyDataset(
        train_documents,
        tokenizer,
        config.block_size,
    )

    validation_dataset = PhilosophyDataset(
        validation_documents,
        tokenizer,
        config.block_size,
    )

    test_dataset = PhilosophyDataset(
        test_documents,
        tokenizer,
        config.block_size,
    )

    if not len(train_dataset):
        raise ValueError("Training dataset is empty.")

    if not len(validation_dataset):
        raise ValueError("Validation dataset is empty.")

    if not len(test_dataset):
        raise ValueError("Test dataset is empty.")

    train_generator = torch.Generator()
    train_generator.manual_seed(SEED)

    train_loader = DataLoader(
        train_dataset,
        batch_size=MICRO_BATCH_SIZE,
        shuffle=True,
        drop_last=False,
        generator=train_generator,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=MICRO_BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=MICRO_BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    steps_per_epoch = math.ceil(
        len(train_loader) / GRAD_ACCUM_STEPS
    )

    total_steps = steps_per_epoch * EPOCHS

    if total_steps == 0:
        raise ValueError("No optimizer steps can be performed.")

    model = PhilosophyModel(config).to(device)

    criterion = nn.CrossEntropyLoss(reduction="sum")

    optimizer = create_optimizer(model)

    scheduler = create_scheduler(
        optimizer,
        total_steps,
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=use_scaler,
    )

    global_step = 0
    start_epoch = 0
    start_batch = 0

    best_validation_loss = float("inf")
    evals_without_improvement = 0

    if RESUME and LAST_CHECKPOINT_PATH.is_file():
        checkpoint = torch.load(
            LAST_CHECKPOINT_PATH,
            map_location="cpu",
            weights_only=True,
        )
        required_keys = {
            "checkpoint_version",
            "model_state_dict",
            "optimizer_state_dict",
            "scheduler_state_dict",
            "scaler_state_dict",
            "config",
            "training_settings",
            "global_step",
            "epoch",
            "next_batch",
            "best_validation_loss",
            "evals_without_improvement",
            "torch_rng_state",
            "cuda_rng_states",
        }

        missing_keys = required_keys - checkpoint.keys()

        if missing_keys:
            raise ValueError(
                "Checkpoint is incomplete or from an older version. "
                f"Missing keys: {sorted(missing_keys)}. "
                "Set RESUME = False or remove the old last checkpoint."
            )

        if checkpoint["checkpoint_version"] != CHECKPOINT_VERSION:
            raise ValueError(
                "Unsupported checkpoint version. "
                "Set RESUME = False or remove the old last checkpoint."
            )

        if checkpoint["config"] != asdict(config):
            raise ValueError(
                "Checkpoint model configuration differs from Config."
            )

        if checkpoint["training_settings"] != training_settings:
            raise ValueError(
                "Resume-critical training settings differ from the checkpoint. "
                "Restore the original settings or start a fresh run."
            )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        scheduler.load_state_dict(
            checkpoint["scheduler_state_dict"]
        )

        if use_scaler:
            scaler.load_state_dict(
                checkpoint["scaler_state_dict"]
            )

        global_step = checkpoint["global_step"]
        start_epoch = checkpoint["epoch"]
        start_batch = checkpoint["next_batch"]

        best_validation_loss = checkpoint["best_validation_loss"]
        evals_without_improvement = checkpoint[
            "evals_without_improvement"
        ]

        if start_epoch > EPOCHS:
            raise ValueError(
                "Checkpoint epoch exceeds the configured epoch limit."
            )

        if start_epoch < EPOCHS and start_batch > len(train_loader):
            raise ValueError(
                "Checkpoint batch position exceeds the training dataset."
            )

        torch.set_rng_state(checkpoint["torch_rng_state"])

        if (
            device.type == "cuda"
            and checkpoint["cuda_rng_states"] is not None
        ):
            torch.cuda.set_rng_state_all(
                checkpoint["cuda_rng_states"]
            )

        del checkpoint

        print(
            f"Resumed at epoch {start_epoch + 1}, "
            f"batch {start_batch}, optimizer step {global_step}."
        )

    else:
        leakage = check_causality(
            model,
            config,
            device,
        )

        if leakage > 1e-3:
            raise RuntimeError(
                f"Causal mask check failed. Maximum leakage: {leakage:.6g}"
            )

        print(
            f"Causal mask check passed: {leakage:.2e}"
        )

        initial_loss = evaluate(
            model,
            validation_loader,
            criterion,
            device,
            amp_dtype,
            max_batches=4,
        )

        print(
            f"Initial validation loss: {initial_loss:.4f}"
        )

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    tokens_per_update = (
        MICRO_BATCH_SIZE
        * GRAD_ACCUM_STEPS
        * config.block_size
    )

    print("=" * 60)
    print("CPT TRAINING")
    print("=" * 60)
    print("Project root:", ROOT)
    print("Corpus:", CORPUS_PATH)
    print("Tokenizer:", TOKENIZER_PATH)
    print("Device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
        print(
            "VRAM:",
            round(
                torch.cuda.get_device_properties(0).total_memory
                / 1024**3,
                2,
            ),
            "GB",
        )

    print(f"Parameters: {parameter_count / 1e6:.2f}M")
    print("Documents:", len(documents))
    print("Training documents:", len(train_documents))
    print("Validation documents:", len(validation_documents))
    print("Test documents:", len(test_documents))
    print("Training sequences:", len(train_dataset))
    print("Validation sequences:", len(validation_dataset))
    print("Test sequences:", len(test_dataset))
    print("Micro-batch size:", MICRO_BATCH_SIZE)
    print("Accumulation steps:", GRAD_ACCUM_STEPS)
    print(
        "Effective batch size:",
        MICRO_BATCH_SIZE * GRAD_ACCUM_STEPS,
    )
    print("Tokens per optimizer update:", tokens_per_update)
    print("Optimizer steps per epoch:", steps_per_epoch)
    print("Total optimizer steps:", total_steps)
    print("Maximum epochs:", EPOCHS)
    print("=" * 60)

    if start_epoch >= EPOCHS:
        print("The configured training epochs are already complete.")

    for epoch in range(start_epoch, EPOCHS):
        model.train()

        train_generator.manual_seed(SEED + epoch)

        train_iterator = iter(train_loader)

        batch_offset = start_batch if epoch == start_epoch else 0

        for _ in range(batch_offset):
            next(train_iterator)

        batches_remaining = len(train_loader) - batch_offset
        batches_processed = batch_offset

        optimizer.zero_grad(set_to_none=True)

        running_loss = 0.0
        running_tokens = 0
        interval_start = time.time()

        evaluated_at_epoch_end = False
        stop_training = False

        while batches_remaining > 0:
            accumulation_size = min(
                GRAD_ACCUM_STEPS,
                batches_remaining,
            )

            accumulation_batches = []

            for _ in range(accumulation_size):
                batch = next(train_iterator)
                accumulation_batches.append(batch)

            total_accumulated_tokens = sum(
                targets.numel()
                for _, targets in accumulation_batches
            )

            accumulated_loss = 0.0

            for input_ids, targets in accumulation_batches:
                input_ids = input_ids.to(
                    device,
                    non_blocking=True,
                )

                targets = targets.to(
                    device,
                    non_blocking=True,
                )

                with autocast_context(device, amp_dtype):
                    logits = model(input_ids)

                    loss_sum = criterion(
                        logits.reshape(-1, logits.size(-1)),
                        targets.reshape(-1),
                    )

                    normalized_loss = (
                        loss_sum / total_accumulated_tokens
                    )

                if use_scaler:
                    scaler.scale(normalized_loss).backward()
                else:
                    normalized_loss.backward()

                accumulated_loss += loss_sum.detach().item()

            if use_scaler:
                scaler.unscale_(optimizer)

            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                GRAD_CLIP,
            )

            previous_scale = scaler.get_scale()

            if use_scaler:
                scaler.step(optimizer)
                scaler.update()

                update_succeeded = (
                    scaler.get_scale() >= previous_scale
                )
            else:
                optimizer.step()
                update_succeeded = True

            optimizer.zero_grad(set_to_none=True)

            batches_processed += accumulation_size
            batches_remaining -= accumulation_size

            running_loss += accumulated_loss
            running_tokens += total_accumulated_tokens

            if update_succeeded:
                scheduler.step()
                global_step += 1

            if (
                update_succeeded
                and global_step > 0
                and global_step % LOG_INTERVAL == 0
            ):
                elapsed = max(
                    time.time() - interval_start,
                    1e-9,
                )

                average_loss = (
                    running_loss / max(running_tokens, 1)
                )

                tokens_per_second = (
                    running_tokens / elapsed
                )

                print(
                    f"Epoch {epoch + 1}/{EPOCHS} "
                    f"| Step {global_step}/{total_steps} "
                    f"| Loss {average_loss:.4f} "
                    f"| Grad norm {float(grad_norm):.2f} "
                    f"| LR {scheduler.get_last_lr()[0]:.2e} "
                    f"| {tokens_per_second:,.0f} tokens/s"
                )

                running_loss = 0.0
                running_tokens = 0
                interval_start = time.time()

            if (
                update_succeeded
                and global_step > 0
                and global_step % EVAL_INTERVAL == 0
            ):
                validation_loss = evaluate(
                    model,
                    validation_loader,
                    criterion,
                    device,
                    amp_dtype,
                )

                print(
                    f"[Evaluation] Epoch {epoch + 1} "
                    f"| Step {global_step} "
                    f"| Validation loss {validation_loss:.4f} "
                    f"| Perplexity "
                    f"{math.exp(min(validation_loss, 20)):.2f}"
                )

                if validation_loss < best_validation_loss:
                    best_validation_loss = validation_loss
                    evals_without_improvement = 0

                    save_best_checkpoint(
                        model,
                        config,
                        global_step,
                        validation_loss,
                    )

                    print("Best checkpoint saved.")
                else:
                    evals_without_improvement += 1

                evaluated_at_epoch_end = (
                    batches_remaining == 0
                )

                if not evaluated_at_epoch_end:
                    state = get_checkpoint_state(
                        model,
                        optimizer,
                        scheduler,
                        scaler,
                        config,
                        global_step,
                        epoch,
                        batches_processed,
                        best_validation_loss,
                        evals_without_improvement,
                        training_settings,
                    )

                    save_checkpoint(
                        state,
                        LAST_CHECKPOINT_PATH,
                    )

                running_loss = 0.0
                running_tokens = 0
                interval_start = time.time()

                if evals_without_improvement >= PATIENCE:
                    print("Early stopping.")
                    stop_training = True
                    break

        if stop_training:
            state = get_checkpoint_state(
                model,
                optimizer,
                scheduler,
                scaler,
                config,
                global_step,
                epoch,
                batches_processed,
                best_validation_loss,
                evals_without_improvement,
                training_settings,
            )

            save_checkpoint(
                state,
                LAST_CHECKPOINT_PATH,
            )

            break

        if not evaluated_at_epoch_end:
            validation_loss = evaluate(
                model,
                validation_loader,
                criterion,
                device,
                amp_dtype,
            )

            print(
                f"[Epoch evaluation] Epoch {epoch + 1}/{EPOCHS} "
                f"| Validation loss {validation_loss:.4f} "
                f"| Perplexity {math.exp(min(validation_loss, 20)):.2f}"
            )

            if validation_loss < best_validation_loss:
                best_validation_loss = validation_loss
                evals_without_improvement = 0

                save_best_checkpoint(
                    model,
                    config,
                    global_step,
                    validation_loss,
                )

                print("Best checkpoint saved.")
            else:
                evals_without_improvement += 1

        state = get_checkpoint_state(
            model,
            optimizer,
            scheduler,
            scaler,
            config,
            global_step,
            epoch + 1,
            0,
            best_validation_loss,
            evals_without_improvement,
            training_settings,
        )

        save_checkpoint(
            state,
            LAST_CHECKPOINT_PATH,
        )

        if evals_without_improvement >= PATIENCE:
            print("Early stopping.")
            break

    print("=" * 60)
    print("TRAINING COMPLETED")
    print("=" * 60)
    print("Optimizer steps:", global_step)
    print("Best validation loss:", best_validation_loss)

    if not BEST_CHECKPOINT_PATH.is_file():
        raise RuntimeError("No best checkpoint was created.")

    best_checkpoint = torch.load(
        BEST_CHECKPOINT_PATH,
        map_location=device,
        weights_only=True,
    )

    model.load_state_dict(
        best_checkpoint["model_state_dict"]
    )

    test_loss = evaluate(
        model,
        test_loader,
        criterion,
        device,
        amp_dtype,
    )

    print("Test loss:", test_loss)
    print(
        "Test perplexity:",
        math.exp(min(test_loss, 20)),
    )
    print("Best checkpoint:", BEST_CHECKPOINT_PATH)
    print("Last checkpoint:", LAST_CHECKPOINT_PATH)


if __name__ == "__main__":
    train()
