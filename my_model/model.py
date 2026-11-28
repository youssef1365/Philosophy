import torch
import torch.nn as nn
from my_model.config import Config
from my_model.embeddings import Embeddings
from my_model.transformer_block import TransformerBlock, RMSNorm


class PhilosophyModel(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.embeddings = Embeddings(config)
        self.blocks = nn.ModuleList([
            TransformerBlock(config)
            for _ in range(config.n_layer)
        ])

        self.final_norm = RMSNorm(config)
        self.lm_head = nn.Linear(
            config.n_embd,
            config.vocab_size,
            bias=False
        )
        self.lm_head.weight = (
            self.embeddings.token_embedding.embedding.weight
        )

    def forward(self, input_ids):
        x = self.embeddings(input_ids)
        for block in self.blocks:
            x = block(x)
        x = self.final_norm(x)
        logits = self.lm_head(x)
        return logits
