from dataclasses import dataclass, field


@dataclass
class Config:
    # value gotten from tokenizer/qwen3_output
    vocab_size: int = 252038
    block_size: int = 1024
    n_embd: int = 768
    n_layer: int = 12
    n_head: int = 12
    dropout: float = 0.1
    bias: bool = True
    rope_theta: float = 1_000_000.0


@dataclass
class QwenCPTConfig:
    base_model_name: str = "Qwen/Qwen3.5-0.8B-Base"  # Matches Qwen3_5Tokenizer (248,077 base tokens)
    base_tokenizer_path: str = "tokenizer/qwen3_base"
    tokenizer_path: str = "tokenizer/qwen3_output"
    block_size: int = 1024

    # LoRA hyperparameters
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: list[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ])
    modules_to_save: list[str] = field(default_factory=lambda: [
        "embed_tokens", "lm_head",
    ])