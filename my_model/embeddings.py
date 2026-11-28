import torch.nn as nn


class TokenEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embedding = nn.Embedding(
            config.vocab_size,
            config.n_embd
        )

    def forward(self, input_ids):
        return self.embedding(input_ids)


class Embeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.token_embedding = TokenEmbedding(config)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, input_ids):
        token_vectors = self.token_embedding(input_ids)
        return self.dropout(token_vectors)
