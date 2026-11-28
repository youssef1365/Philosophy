import argparse
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from my_model.config import QwenCPTConfig

ROOT = Path(__file__).resolve().parent
ADAPTER_DIR = ROOT / "checkpoints" / "qwen_philosophy_lora"


def main():
    parser = argparse.ArgumentParser(description="Generate philosophical text from Qwen LoRA CPT model")
    parser.add_argument("--prompt", type=str, default="Epistemology examines the nature of knowledge because", help="Prompt text")
    parser.add_argument("--max_new_tokens", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.9)
    args = parser.parse_args()

    if not ADAPTER_DIR.exists():
        raise FileNotFoundError(f"LoRA checkpoint not found at {ADAPTER_DIR}. Run training/train_qwen_cpt.py first.")

    cfg = QwenCPTConfig()
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.bfloat16 if device in ("cuda", "mps") else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(str(ADAPTER_DIR))
    base_model = AutoModelForCausalLM.from_pretrained(cfg.base_model_name, torch_dtype=dtype)
    base_model.resize_token_embeddings(len(tokenizer))

    model = PeftModel.from_pretrained(base_model, str(ADAPTER_DIR))
    model.to(device)
    model.eval()

    inputs = tokenizer(args.prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=True,
            temperature=args.temperature,
            top_p=args.top_p,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.eos_token_id,
        )

    print("\n" + "=" * 60)
    print(tokenizer.decode(outputs[0], skip_special_tokens=True))
    print("=" * 60)


if __name__ == "__main__":
    main()
