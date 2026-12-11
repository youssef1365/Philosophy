
import gc
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from my_model.config import QwenCPTConfig


ROOT = Path(__file__).resolve().parent

CPT_ADAPTER_DIR = ROOT / "checkpoints" / "qwen_philosophy_lora"
SFT_ADAPTER_DIR = ROOT / "checkpoints" / "qwen_philosophy_sft_lora"
TEST_PATH = ROOT / "data" / "sft" / "sft_philosophy_test.jsonl"

OUTPUT_PATH = ROOT / "evaluation_results.json"

MAX_SEQ_LENGTH = 512
MAX_NEW_TOKENS = 128
NUM_GENERATION_SAMPLES = 3

cfg = QwenCPTConfig()

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if DEVICE.type == "cuda":
    DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
else:
    DTYPE = torch.float32


def load_test_data():
    examples = []

    with open(TEST_PATH, "r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number}: {exc}"
                )

            messages = record.get("messages")

            if not isinstance(messages, list) or len(messages) < 2:
                continue

            if messages[-1].get("role") != "assistant":
                continue

            if not all(
                isinstance(message.get("role"), str)
                and isinstance(message.get("content"), str)
                for message in messages
            ):
                continue

            examples.append(messages)

    if not examples:
        raise ValueError("No valid test examples found.")

    return examples


def encode_messages(tokenizer, messages, add_generation_prompt):
    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
    )

    encoded = tokenizer(
        rendered,
        add_special_tokens=False,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_SEQ_LENGTH,
    )

    return encoded["input_ids"]


def load_model(model_name, adapter_dir=None):
    print(f"\nLoading {model_name}...")

    model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model_name,
        torch_dtype=DTYPE,
        low_cpu_mem_usage=True,
    )

    model.resize_token_embeddings(len(tokenizer))

    if adapter_dir is not None:
        if not adapter_dir.is_dir():
            raise FileNotFoundError(
                f"Adapter directory not found: {adapter_dir}"
            )

        model = PeftModel.from_pretrained(
            model,
            str(adapter_dir),
            is_trainable=False,
        )

    model.to(DEVICE)
    model.eval()

    return model


@torch.inference_mode()
def evaluate_model(model, examples):
    total_loss = 0.0
    total_tokens = 0
    total_correct_1 = 0
    total_correct_5 = 0
    total_correct_10 = 0
    evaluated_examples = 0
    skipped_examples = 0

    for messages in examples:
        prompt_messages = messages[:-1]

        prompt_ids = encode_messages(
            tokenizer,
            prompt_messages,
            add_generation_prompt=True,
        )

        full_ids = encode_messages(
            tokenizer,
            messages,
            add_generation_prompt=False,
        )

        prompt_length = prompt_ids.shape[1]

        if full_ids.shape[1] <= prompt_length:
            skipped_examples += 1
            continue

        if not torch.equal(
            full_ids[:, :prompt_length],
            prompt_ids,
        ):
            raise ValueError(
                "Prompt tokenization does not match the beginning "
                "of the full conversation. Check the chat template."
            )

        input_ids = full_ids.to(DEVICE)
        attention_mask = torch.ones_like(input_ids)

        labels = input_ids.clone()
        labels[:, :prompt_length] = -100

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )

        shift_logits = outputs.logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()

        valid = shift_labels != -100

        if not valid.any():
            skipped_examples += 1
            continue

        logits = shift_logits[valid].float()
        targets = shift_labels[valid]

        loss_sum = F.cross_entropy(
            logits,
            targets,
            reduction="sum",
        )

        total_loss += loss_sum.item()
        total_tokens += targets.numel()

        predictions = logits.argmax(dim=-1)
        total_correct_1 += (predictions == targets).sum().item()

        top_5 = logits.topk(
            min(5, logits.shape[-1]),
            dim=-1,
        ).indices

        top_10 = logits.topk(
            min(10, logits.shape[-1]),
            dim=-1,
        ).indices

        total_correct_5 += (
            top_5 == targets.unsqueeze(-1)
        ).any(dim=-1).sum().item()

        total_correct_10 += (
            top_10 == targets.unsqueeze(-1)
        ).any(dim=-1).sum().item()

        evaluated_examples += 1

        del outputs, logits, targets, shift_logits, shift_labels

    if total_tokens == 0:
        raise RuntimeError("No assistant tokens were evaluated.")

    average_loss = total_loss / total_tokens

    return {
        "loss": average_loss,
        "perplexity": math.exp(min(average_loss, 20)),
        "top1_accuracy": 100 * total_correct_1 / total_tokens,
        "top5_accuracy": 100 * total_correct_5 / total_tokens,
        "top10_accuracy": 100 * total_correct_10 / total_tokens,
        "tokens": total_tokens,
        "examples": evaluated_examples,
        "skipped_examples": skipped_examples,
    }


@torch.inference_mode()
def generate_samples(model, examples):
    samples = []

    for messages in examples[:NUM_GENERATION_SAMPLES]:
        prompt_ids = encode_messages(
            tokenizer,
            messages[:-1],
            add_generation_prompt=True,
        ).to(DEVICE)

        attention_mask = torch.ones_like(prompt_ids)

        output = model.generate(
            input_ids=prompt_ids,
            attention_mask=attention_mask,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

        generated_ids = output[0, prompt_ids.shape[1]:]

        generated_text = tokenizer.decode(
            generated_ids,
            skip_special_tokens=True,
        )

        samples.append({
            "prompt": messages[-2]["content"],
            "reference": messages[-1]["content"],
            "generated": generated_text,
        })

    return samples


def cleanup_model(model):
    del model
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def print_metrics(name, metrics):
    print(f"\n{'=' * 55}")
    print(name)
    print("=" * 55)

    print(f"Loss:              {metrics['loss']:.4f}")
    print(f"Perplexity:        {metrics['perplexity']:.2f}")
    print(f"Top-1 accuracy:    {metrics['top1_accuracy']:.4f}%")
    print(f"Top-5 accuracy:    {metrics['top5_accuracy']:.4f}%")
    print(f"Top-10 accuracy:   {metrics['top10_accuracy']:.4f}%")
    print(f"Tokens:            {metrics['tokens']:,}")
    print(f"Examples:          {metrics['examples']:,}")
    print(f"Skipped examples:  {metrics['skipped_examples']:,}")


def main():
    global tokenizer

    print(f"Device: {DEVICE}")
    print(f"Dtype: {DTYPE}")

    if not TEST_PATH.is_file():
        raise FileNotFoundError(TEST_PATH)

    print("\nLoading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        str(ROOT / cfg.tokenizer_path),
        trust_remote_code=True,
        local_files_only=True,
    )

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Vocabulary size: {len(tokenizer):,}")

    examples = load_test_data()

    print(f"Test examples: {len(examples):,}")
    print(f"Test file: {TEST_PATH}")

    models = [
        ("Base Qwen", None),
        ("CPT", CPT_ADAPTER_DIR),
        ("SFT", SFT_ADAPTER_DIR),
    ]

    results = {}

    for name, adapter_dir in models:
        model = load_model(name, adapter_dir)

        print(f"\nEvaluating {name}...")

        metrics = evaluate_model(model, examples)
        results[name] = {"metrics": metrics}

        print_metrics(name, metrics)

        print(f"\nGenerating samples for {name}...")

        results[name]["generation_samples"] = generate_samples(
            model,
            examples,
        )

        cleanup_model(model)

    print(f"\n{'=' * 65}")
    print("FINAL COMPARISON")
    print("=" * 65)

    print(
        f"{'Model':<15}"
        f"{'Loss':>10}"
        f"{'PPL':>10}"
        f"{'Top-1':>12}"
        f"{'Top-5':>12}"
        f"{'Top-10':>12}"
    )

    for name in ("Base Qwen", "CPT", "SFT"):
        m = results[name]["metrics"]

        print(
            f"{name:<15}"
            f"{m['loss']:>10.4f}"
            f"{m['perplexity']:>10.2f}"
            f"{m['top1_accuracy']:>11.2f}%"
            f"{m['top5_accuracy']:>11.2f}%"
            f"{m['top10_accuracy']:>11.2f}%"
        )

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)

    print(f"\nFull results saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
