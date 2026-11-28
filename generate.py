import sys
import argparse
from pathlib import Path
import torch
from tokenizers import Tokenizer

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from model.model import GPT

CHECKPOINT_PATH = BASE_DIR / "checkpoints" / "best_model.pt"
TOKENIZER_PATH = BASE_DIR / "model" / "tokenizer.json"


def main():
    parser = argparse.ArgumentParser(description="Generate philosophical text using trained GPT")
    parser.add_argument("--prompt", type=str, default="The nature of virtue is", help="Initial prompt text")
    parser.add_argument("--tokens", type=int, default=50, help="Number of tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature")
    parser.add_argument("--top_k", type=int, default=25, help="Top-k filtering")
    args = parser.parse_args()

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Checkpoint not found at: {CHECKPOINT_PATH}. Run train.py first.")

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    # Load tokenizer
    tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))

    # Load checkpoint
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    cfg = checkpoint["cfg"]
    model = GPT(cfg)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    print(f"\nModel: {model.num_params() / 1e6:.2f}M parameters | Best Val Loss: {checkpoint.get('val_loss', 0):.4f}")
    print(f"Prompt: \"{args.prompt}\"\n" + "-" * 50)

    # Encode prompt
    prompt_ids = torch.tensor([tokenizer.encode(args.prompt).ids], dtype=torch.long, device=device)

    # Generate
    with torch.no_grad():
        out_ids = model.generate(prompt_ids, max_new_tokens=args.tokens, temperature=args.temperature, top_k=args.top_k)

    generated_text = tokenizer.decode(out_ids[0].tolist())
    print(generated_text)
    print("-" * 50)


if __name__ == "__main__":
    main()
