"""
Test / evaluate the SFT philosophy adapter.

Examples:
  python test_sft.py                              # eval on the val set + generate 3 samples
  python test_sft.py --data data/sft/sft_philosophy_test.jsonl
  python test_sft.py --baseline                   # also evaluate the CPT-only adapter
  python test_sft.py --prompt "What is Kant's categorical imperative?"
  python test_sft.py --skip-eval --num-samples 5
"""
import argparse
import gc
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from my_model.config import QwenCPTConfig

CPT_ADAPTER_DIR = ROOT / "checkpoints" / "qwen_philosophy_lora"
SFT_ADAPTER_DIR = ROOT / "checkpoints" / "qwen_philosophy_sft_lora"
DEFAULT_DATA = ROOT / "data" / "sft" / "sft_philosophy_val.jsonl"
MAX_SEQ_LENGTH = 512


# ----------------------------------------------------------------------
# Setup helpers
# ----------------------------------------------------------------------
def get_device_and_dtype():
    if torch.cuda.is_available():
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.device("cuda"), dtype
    if torch.backends.mps.is_available():
        return torch.device("mps"), torch.float32
    return torch.device("cpu"), torch.float32


def load_tokenizer(cfg, adapter_dir):
    # Prefer the tokenizer saved with the SFT adapter; fall back to the config path.
    if (adapter_dir / "tokenizer_config.json").is_file():
        path = adapter_dir
    else:
        path = ROOT / cfg.tokenizer_path
    tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
    if tokenizer.chat_template is None:
        raise ValueError("Tokenizer has no chat template.")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def load_model(cfg, tokenizer, adapter_dir, device, dtype):
    """Same order as training: base -> resize embeddings -> attach adapter."""
    if not (adapter_dir / "adapter_config.json").is_file():
        raise FileNotFoundError(f"No adapter found at {adapter_dir}")

    model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model_name, dtype=dtype, low_cpu_mem_usage=True
    )
    model.resize_token_embeddings(len(tokenizer))
    model = PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=False)
    model.to(device)
    model.eval()
    model.config.use_cache = True
    return model


def free_model(model):
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ----------------------------------------------------------------------
# Data (same masking logic as training)
# ----------------------------------------------------------------------
def load_examples(path, tokenizer):
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    examples, rejected = [], 0
    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            messages = record["messages"]
            if messages[-1].get("role") != "assistant" or not messages[-1]["content"].strip():
                rejected += 1
                continue

            prompt_text = tokenizer.apply_chat_template(
                messages[:-1], tokenize=False, add_generation_prompt=True
            )
            full_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )
            prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
            full_ids = tokenizer.encode(full_text, add_special_tokens=False)

            if len(full_ids) > MAX_SEQ_LENGTH or len(prompt_ids) >= len(full_ids):
                rejected += 1
                continue
            if full_ids[: len(prompt_ids)] != prompt_ids:
                raise ValueError(f"Line {line_number}: prompt is not a prefix of the full text.")

            examples.append({
                "messages": messages,
                "input_ids": full_ids,
                "labels": [-100] * len(prompt_ids) + full_ids[len(prompt_ids):],
            })

    if not examples:
        raise ValueError(f"No valid examples in {path}")
    print(f"Loaded {len(examples):,} examples from {path.name} ({rejected} rejected)")
    return examples


# ----------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------
@torch.no_grad()
def evaluate(model, examples, device):
    """Token-weighted loss over supervised (assistant) tokens only."""
    total_loss, total_tokens = 0.0, 0
    per_example = []

    for i, ex in enumerate(examples):
        input_ids = torch.tensor([ex["input_ids"]], device=device)
        labels = torch.tensor([ex["labels"]], device=device)

        logits = model(input_ids=input_ids).logits
        shift_logits = logits[:, :-1, :].float()
        shift_labels = labels[:, 1:]

        n_tokens = (shift_labels != -100).sum().item()
        loss_sum = F.cross_entropy(
            shift_logits.reshape(-1, shift_logits.size(-1)),
            shift_labels.reshape(-1),
            ignore_index=-100,
            reduction="sum",
        ).item()

        total_loss += loss_sum
        total_tokens += n_tokens
        per_example.append((loss_sum / max(n_tokens, 1), i))

        if (i + 1) % 50 == 0:
            print(f"  evaluated {i + 1}/{len(examples)}")

    avg = total_loss / total_tokens
    return {
        "loss": avg,
        "perplexity": math.exp(min(avg, 20)),
        "tokens": total_tokens,
        "per_example": per_example,
    }


def report(name, result, examples, worst_k=3):
    print(f"\n=== {name} ===")
    print(f"Loss:        {result['loss']:.4f}")
    print(f"Perplexity:  {result['perplexity']:.2f}")
    print(f"Tokens:      {result['tokens']:,}")

    worst = sorted(result["per_example"], reverse=True)[:worst_k]
    print(f"Highest-loss examples:")
    for loss, idx in worst:
        question = next(
            (m["content"] for m in reversed(examples[idx]["messages"]) if m["role"] == "user"),
            "",
        )
        print(f"  [{idx}] loss={loss:.3f} | {question[:100].strip()!r}")


# ----------------------------------------------------------------------
# Generation
# ----------------------------------------------------------------------
@torch.no_grad()
def generate(model, tokenizer, messages, device, max_new_tokens, temperature, repetition_penalty):
    prompt_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False).to(device)

    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        repetition_penalty=repetition_penalty,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    if temperature > 0:
        gen_kwargs.update(do_sample=True, temperature=temperature, top_p=0.9)
    else:
        gen_kwargs.update(do_sample=False)

    output = model.generate(**inputs, **gen_kwargs)
    new_tokens = output[0, inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def run_generation(model, tokenizer, examples, args, device):
    print("\n=== Generation samples ===")

    jobs = []
    if args.prompt:
        for p in args.prompt:
            jobs.append(([{"role": "user", "content": p}], None))
    else:
        for ex in examples[: args.num_samples]:
            jobs.append((ex["messages"][:-1], ex["messages"][-1]["content"]))

    for n, (messages, reference) in enumerate(jobs, start=1):
        question = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        answer = generate(
            model, tokenizer, messages, device,
            args.max_new_tokens, args.temperature, args.repetition_penalty,
        )
        print(f"\n--- Sample {n} ---")
        print(f"PROMPT:\n{question}\n")
        print(f"MODEL:\n{answer}\n")
        if reference is not None:
            print(f"REFERENCE:\n{reference}\n")

        # Cheap sanity flags
        if not answer:
            print("[warn] empty generation")
        elif len(set(answer.split())) < max(5, len(answer.split()) // 6):
            print("[warn] output looks highly repetitive")


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Evaluate the SFT philosophy adapter.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA,
                        help="JSONL file with {'messages': [...]} records.")
    parser.add_argument("--adapter", type=Path, default=SFT_ADAPTER_DIR)
    parser.add_argument("--baseline", action="store_true",
                        help="Also evaluate the CPT-only adapter on the same data.")
    parser.add_argument("--max-examples", type=int, default=None,
                        help="Limit the number of eval examples (quick check).")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--skip-generate", action="store_true")
    parser.add_argument("--prompt", action="append",
                        help="Custom prompt (repeatable). Overrides dataset samples.")
    parser.add_argument("--num-samples", type=int, default=3)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="0 = greedy decoding.")
    parser.add_argument("--repetition-penalty", type=float, default=1.1)
    args = parser.parse_args()

    cfg = QwenCPTConfig()
    device, dtype = get_device_and_dtype()
    print(f"Device: {device} | Dtype: {dtype}")

    tokenizer = load_tokenizer(cfg, args.adapter)
    print(f"Vocabulary size: {len(tokenizer):,}")

    examples = load_examples(args.data, tokenizer)
    if args.max_examples:
        examples = examples[: args.max_examples]

    # ---- SFT adapter ----
    print(f"\nLoading SFT adapter: {args.adapter}")
    model = load_model(cfg, tokenizer, args.adapter, device, dtype)

    sft_result = None
    if not args.skip_eval:
        print("\nEvaluating SFT adapter...")
        sft_result = evaluate(model, examples, device)
        report("SFT adapter", sft_result, examples)

    if not args.skip_generate:
        run_generation(model, tokenizer, examples, args, device)

    free_model(model)

    # ---- Optional CPT baseline ----
    if args.baseline and not args.skip_eval:
        print(f"\nLoading CPT baseline: {CPT_ADAPTER_DIR}")
        model = load_model(cfg, tokenizer, CPT_ADAPTER_DIR, device, dtype)
        print("\nEvaluating CPT baseline...")
        cpt_result = evaluate(model, examples, device)
        report("CPT baseline (no SFT)", cpt_result, examples)
        free_model(model)

        delta = cpt_result["loss"] - sft_result["loss"]
        print(f"\nSFT improvement over CPT: {delta:+.4f} loss "
              f"({cpt_result['perplexity']:.2f} -> {sft_result['perplexity']:.2f} perplexity)")
        if delta <= 0:
            print("[warn] SFT is not better than the CPT baseline on this data.")


if __name__ == "__main__":
    main()