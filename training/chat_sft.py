"""
python chat_sft.py
python chat_sft.py --system "You are a philosophy tutor." --temperature 0.7

"""
import argparse
from pathlib import Path

from my_model.config import QwenCPTConfig
from test_sft import (
    SFT_ADAPTER_DIR, MAX_SEQ_LENGTH,
    get_device_and_dtype, load_tokenizer, load_model, generate,
)


def trim_history(tokenizer, system, history, max_new_tokens):
    """Drop the oldest turns until the prompt fits the trained context length."""
    budget = MAX_SEQ_LENGTH - max_new_tokens
    while len(history) > 1:
        msgs = ([{"role": "system", "content": system}] if system else []) + history
        text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        if len(tokenizer.encode(text, add_special_tokens=False)) <= budget:
            break
        history = history[2:]  # remove oldest user+assistant pair
    return history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", type=Path, default=SFT_ADAPTER_DIR)
    parser.add_argument("--system", type=str, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--repetition-penalty", type=float, default=1.1)
    args = parser.parse_args()

    cfg = QwenCPTConfig()
    device, dtype = get_device_and_dtype()
    tokenizer = load_tokenizer(cfg, args.adapter)
    model = load_model(cfg, tokenizer, args.adapter, device, dtype)

    history = []
    print("\nChat ready. /reset to clear history, /quit to exit.\n")

    while True:
        try:
            user = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        if user == "/quit":
            break
        if user == "/reset":
            history = []
            print("[history cleared]\n")
            continue

        history.append({"role": "user", "content": user})
        history = trim_history(tokenizer, args.system, history, args.max_new_tokens)

        messages = ([{"role": "system", "content": args.system}] if args.system else []) + history
        answer = generate(
            model, tokenizer, messages, device,
            args.max_new_tokens, args.temperature, args.repetition_penalty,
        )
        print(f"\nModel: {answer}\n")
        history.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()