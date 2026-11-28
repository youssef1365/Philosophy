from dataclasses import dataclass

@dataclass
class Config:
    # value gotten from tokenizer
    vocab_size: int = 252059
    block_size: int = 1024 # block processed per iteration
    n_embd: int = 768 # embeddings val
    n_layer: int = 12 # nn layers
    n_head: int = 12 # attention heads
    # Feed-forward network
    dropout: float = 0.1
    bias: bool = True
    rope_theta: float = 1_000_000.0 # base frequency for RoPE
