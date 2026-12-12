"""A small pre-LayerNorm transformer encoder with two classification heads.

Written out by hand (no nn.TransformerEncoder) so every weight is easy to reach
for pruning. Each block carries two mask buffers that are all ones after training:
  head_mask   [n_heads]  - set an entry to 0 to switch off an attention head
  neuron_mask [d_ff]     - set an entry to 0 to switch off an MLP hidden neuron
Unstructured (per-weight) pruning can be done directly on the Linear weights,
e.g. with torch.nn.utils.prune.
"""
import math
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F

TASKS = {"S": 2, "P": 2}   # S: speaker (0 other, 1 Socrates); P: persona (0 A, 1 B)


@dataclass
class Config:
    vocab_size: int = 8000
    max_len: int = 128
    d_model: int = 256
    n_heads: int = 4
    d_ff: int = 1024
    n_layers: int = 4
    dropout: float = 0.1

    def to_dict(self):
        return asdict(self)


class Attention(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.h, self.dk = c.n_heads, c.d_model // c.n_heads
        self.q = nn.Linear(c.d_model, c.d_model)
        self.k = nn.Linear(c.d_model, c.d_model)
        self.v = nn.Linear(c.d_model, c.d_model)
        self.o = nn.Linear(c.d_model, c.d_model)
        self.drop = nn.Dropout(c.dropout)
        self.register_buffer("head_mask", torch.ones(c.n_heads))

    def forward(self, x, pad):              # pad: [B, T] True where padding
        B, T, D = x.shape
        q, k, v = (f(x).view(B, T, self.h, self.dk).transpose(1, 2) for f in (self.q, self.k, self.v))
        att = (q @ k.transpose(-1, -2)) / math.sqrt(self.dk)
        att = att.masked_fill(pad[:, None, None, :], float("-inf"))
        att = self.drop(att.softmax(-1))
        y = att @ v                          # [B, h, T, dk]
        y = y * self.head_mask[None, :, None, None]
        self.last_attn = att.detach() if getattr(self, "keep_attn", False) else None
        return self.o(y.transpose(1, 2).reshape(B, T, D))


class MLP(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.fc1 = nn.Linear(c.d_model, c.d_ff)
        self.fc2 = nn.Linear(c.d_ff, c.d_model)
        self.drop = nn.Dropout(c.dropout)
        self.register_buffer("neuron_mask", torch.ones(c.d_ff))
        self.last_act = None

    def forward(self, x):
        a = F.gelu(self.fc1(x)) * self.neuron_mask
        if getattr(self, "keep_act", False):
            self.last_act = a.detach()
        return self.fc2(self.drop(a))


class Block(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(c.d_model), nn.LayerNorm(c.d_model)
        self.attn, self.mlp = Attention(c), MLP(c)
        self.drop = nn.Dropout(c.dropout)

    def forward(self, x, pad):
        x = x + self.drop(self.attn(self.ln1(x), pad))
        return x + self.drop(self.mlp(self.ln2(x)))


class SocratesModel(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.cfg = c
        self.tok = nn.Embedding(c.vocab_size, c.d_model)
        self.pos = nn.Embedding(c.max_len, c.d_model)
        self.drop = nn.Dropout(c.dropout)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.n_layers))
        self.ln_f = nn.LayerNorm(c.d_model)
        self.heads = nn.ModuleDict({t: nn.Linear(c.d_model, n) for t, n in TASKS.items()})
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)

    def encode(self, ids):                   # ids: [B, T], position 0 is [CLS]
        pad = ids.eq(0)
        x = self.drop(self.tok(ids) + self.pos.weight[: ids.size(1)][None])
        for b in self.blocks:
            x = b(x, pad)
        return self.ln_f(x[:, 0])            # [CLS] representation

    def forward(self, ids, task):
        return self.heads[task](self.encode(ids))
