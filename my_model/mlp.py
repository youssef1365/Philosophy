import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden_dim = 4 * config.n_embd
        self.gate_proj = nn.Linear(
            config.n_embd,
            hidden_dim,
            bias=config.bias
        )
        self.up_proj = nn.Linear(
            config.n_embd,
            hidden_dim,
            bias=config.bias
        )
        self.down_proj = nn.Linear(
            hidden_dim,
            config.n_embd,
            bias=config.bias
        )
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        gate = F.silu(self.gate_proj(x))
        up = self.up_proj(x)
        output = gate * up
        output = self.down_proj(output)
        return self.dropout(output)
