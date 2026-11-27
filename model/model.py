import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------
# BRIQUE 1 : configuration
# ----------------------------------------------------------------------
@dataclass
class Config:
    vocab_size: int = 2000   # taille du vocabulaire (celle de votre tokenizer)
    block_size: int = 256    # longueur max du contexte
    n_layer: int = 6         # nombre de blocs Transformer
    n_head: int = 6          # nombre de têtes d'attention
    n_embd: int = 384        # taille des vecteurs (C)
    dropout: float = 0.1


# ----------------------------------------------------------------------
# BRIQUE 2 : attention causale multi-têtes
# ----------------------------------------------------------------------
class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0, "n_embd doit être divisible par n_head"
        self.n_head = cfg.n_head
        self.n_embd = cfg.n_embd

        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)   # Q, K, V d'un coup
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)      # regroupe les têtes

        self.attn_drop = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)

        # Masque triangulaire : 1 = autorisé, 0 = interdit (le futur)
        mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size))
        self.register_buffer("mask", mask.view(1, 1, cfg.block_size, cfg.block_size))

    def forward(self, x):
        B, T, C = x.shape

        # 1) Q, K, V
        q, k, v = self.qkv(x).split(self.n_embd, dim=2)          # 3 x (B, T, C)

        # 2) Séparer en têtes : (B, T, C) -> (B, n_head, T, hs)
        hs = C // self.n_head
        q = q.view(B, T, self.n_head, hs).transpose(1, 2)
        k = k.view(B, T, self.n_head, hs).transpose(1, 2)
        v = v.view(B, T, self.n_head, hs).transpose(1, 2)

        # 3) Scores Q.K (divisés par racine de hs)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(hs)          # (B, n_head, T, T)

        # 4) Masque causal
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))

        # 5) Softmax -> pourcentages
        att = F.softmax(att, dim=-1)
        att = self.attn_drop(att)

        # 6) Moyenne pondérée des V
        y = att @ v                                              # (B, n_head, T, hs)

        # 7) Recoller les têtes
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(y))


# ----------------------------------------------------------------------
# BRIQUE 3 : MLP + bloc Transformer
# ----------------------------------------------------------------------
class MLP(nn.Module):
    """Chaque token « réfléchit » seul : C -> 4C -> C."""
    def __init__(self, cfg):
        super().__init__()
        self.fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd)
        self.proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        x = self.fc(x)
        x = F.gelu(x)
        x = self.proj(x)
        return self.drop(x)


class Block(nn.Module):
    """Un bloc = attention + MLP, avec LayerNorm et connexions résiduelles."""
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))   # communiquer entre tokens
        x = x + self.mlp(self.ln2(x))    # réfléchir token par token
        return x


# ----------------------------------------------------------------------
# BRIQUE 4 : modèle complet
# ----------------------------------------------------------------------
class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

        # Poids partagés entre l'embedding d'entrée et la sortie (économise des paramètres)
        self.head.weight = self.tok_emb.weight

        # Initialisation des poids
        self.apply(self._init_weights)
        for name, p in self.named_parameters():
            if name.endswith("proj.weight"):   # couches de sortie des blocs
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self):
        """Nombre de paramètres (les poids partagés ne sont comptés qu'une fois)."""
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.cfg.block_size, "séquence plus longue que block_size"

        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))   # (B, T, C)

        for block in self.blocks:
            x = block(x)

        x = self.ln_f(x)
        logits = self.head(x)                                  # (B, T, vocab_size)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),   # (B*T, vocab)
                targets.view(-1),                   # (B*T)
            )
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """Génère du texte token par token à partir de idx (B, T)."""
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.block_size:]           # garder le contexte max
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature            # dernier token seulement
            if top_k is not None:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_tok], dim=1)
        return idx


# ----------------------------------------------------------------------
# BRIQUE 5 : tests (lancer : python model.py)
# ----------------------------------------------------------------------
if __name__ == "__main__":
    torch.manual_seed(42)
    cfg = Config()
    model = GPT(cfg)

    # Test 1 : formes
    idx = torch.randint(0, cfg.vocab_size, (4, 16))
    targets = torch.randint(0, cfg.vocab_size, (4, 16))
    logits, loss = model(idx, targets)
    print("Test 1 - forme des logits :", tuple(logits.shape),
          "(attendu (4, 16, %d))" % cfg.vocab_size)

    # Test 2 : perte initiale ~ ln(vocab)
    print("Test 2 - perte initiale   : %.3f | ln(vocab) = %.3f"
          % (loss.item(), math.log(cfg.vocab_size)))

    # Test 3 : nombre de paramètres
    print("Test 3 - paramètres       : %.2f M" % (model.num_params() / 1e6))

    # Test 4 : le modèle ne voit pas le futur
    model.eval()
    a = torch.randint(0, cfg.vocab_size, (1, 8))
    b = a.clone()
    b[:, 5:] = torch.randint(0, cfg.vocab_size, (1, 3))   # on change les tokens 5, 6, 7
    la, _ = model(a)
    lb, _ = model(b)
    print("Test 4 - passé inchangé   :", torch.allclose(la[:, :5], lb[:, :5], atol=1e-5),
          "(attendu True)")
    print("         futur modifié    :", not torch.allclose(la[:, 5:], lb[:, 5:], atol=1e-5),
          "(attendu True)")

    # Test 5 : le modèle sait apprendre (surapprendre un seul lot)
    small = Config(vocab_size=100, block_size=32, n_layer=2, n_head=2, n_embd=64, dropout=0.0)
    m = GPT(small)
    m.train()
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    x = torch.randint(0, 100, (8, 32))
    y = torch.randint(0, 100, (8, 32))
    for step in range(201):
        _, l = m(x, y)
        opt.zero_grad()
        l.backward()
        opt.step()
        if step % 50 == 0:
            print("Test 5 - pas %3d, perte = %.3f" % (step, l.item()))
    print("         (la perte doit descendre vers 0)")

    # Test 6 : génération (le texte sera du bruit, le modèle n'est pas entraîné)
    out = m.generate(x[:1, :5], max_new_tokens=10)
    print("Test 6 - génération       :", tuple(out.shape), "(attendu (1, 15))")
