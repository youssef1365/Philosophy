import torch
import torch.nn as nn
from my_model.attention import CausalSelfAttention
from my_model.mlp import MLP


class RMSNorm(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.eps = 1e-6
        self.weight = nn.Parameter(
            torch.ones(config.n_embd)
        )

    def forward(self, x):
        input_dtype = x.dtype
        x = x.float()
        rms = torch.sqrt(
            x.pow(2).mean(dim=-1, keepdim=True) + self.eps
        )
        x = x / rms
        return (self.weight * x).to(input_dtype)


class TransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attention_norm = RMSNorm(config)
        self.attention = CausalSelfAttention(config)
        self.mlp_norm = RMSNorm(config)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attention(
            self.attention_norm(x)
        )
        x = x + self.mlp(
            self.mlp_norm(x)
        )
        return x
