import torch
import torch.nn as nn
import torch.nn.functional as F

class RotaryEmbedding(nn.Module): # adds positional information to Query and Key

    def __init__(self, config):
        super().__init__()
        head_dim = config.n_embd // config.n_head
        # RoPE inverse frequencies
        inv_freq = 1.0 / (config.rope_theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
    def rotate_half(self, x):
        first_half = x[..., :x.shape[-1] // 2]
        second_half = x[..., x.shape[-1] // 2:]
        return torch.cat((-second_half, first_half), dim=-1)
    def forward(self, q, k):
        sequence_length = q.shape[-2]
        positions = torch.arange(
            sequence_length,
            device=q.device
        )
        frequencies = torch.outer(
            positions.float(),
            self.inv_freq.float()
        )
        frequencies = torch.cat(
            (frequencies, frequencies),
            dim=-1
        )
        cos = frequencies.cos()[None, None, :, :].to(q.dtype)
        sin = frequencies.sin()[None, None, :, :].to(q.dtype)
        q = q * cos + self.rotate_half(q) * sin
        k = k * cos + self.rotate_half(k) * sin
        return q, k

class CausalSelfAttention(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head
        self.q_proj = nn.Linear(
            config.n_embd, config.n_embd, bias=config.bias
        )
        self.k_proj = nn.Linear(
            config.n_embd, config.n_embd, bias=config.bias
        )
        self.v_proj = nn.Linear(
            config.n_embd, config.n_embd, bias=config.bias
        )
        self.out_proj = nn.Linear(
            config.n_embd, config.n_embd, bias=config.bias
        )
        self.rope = RotaryEmbedding(config)
        self.attention_dropout = config.dropout
        self.residual_dropout = nn.Dropout(config.dropout)

    def forward(self, x):

        batch_size, sequence_length, embedding_dim = x.shape
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        q = q.view(
            batch_size, sequence_length,
            self.n_head, self.head_dim
        ).transpose(1, 2)
        k = k.view(
            batch_size, sequence_length,
            self.n_head, self.head_dim
        ).transpose(1, 2)
        v = v.view(
            batch_size, sequence_length,
            self.n_head, self.head_dim
        ).transpose(1, 2)
        q, k = self.rope(q, k)
        attention = F.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=True,
            dropout_p=(
                self.attention_dropout if self.training else 0.0
            )
        )
        attention = attention.transpose(1, 2).contiguous()
        attention = attention.view(
            batch_size, sequence_length, embedding_dim
        )
        output = self.out_proj(attention)
        return self.residual_dropout(output)
