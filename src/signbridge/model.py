"""Transformer encoder for isolated sign recognition over landmark sequences."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, dim: int, max_len: int = 1024):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, dim, 2) * (-math.log(10000.0) / dim))
        pe = torch.zeros(max_len, dim)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[: x.size(1)].unsqueeze(0)


class EncoderLayer(nn.Module):
    """Pre-norm transformer block with export-friendly attention (dynamic shapes)."""

    def __init__(self, d_model: int, n_heads: int, ff_dim: int, dropout: float):
        super().__init__()
        assert d_model % n_heads == 0
        self.h, self.dh = n_heads, d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.attn_drop = dropout
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, ff_dim), nn.GELU(), nn.Dropout(dropout),
                                nn.Linear(ff_dim, d_model))

    def forward(self, x: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
        # keep: (B, 1, 1, T) bool, True = real token
        B = x.size(0)
        q, k, v = self.qkv(self.norm1(x)).reshape(B, -1, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=keep,
                                           dropout_p=self.attn_drop if self.training else 0.0)
        a = a.transpose(1, 2).reshape(B, -1, self.h * self.dh)
        x = x + self.drop(self.proj(a))
        return x + self.drop(self.ff(self.norm2(x)))


class SignTransformer(nn.Module):
    """[CLS] + frame embeddings -> TransformerEncoder -> class logits.

    forward(x, pad_mask): x (B, T, F) float, pad_mask (B, T) bool, True = padding.
    """

    def __init__(self, in_dim: int, num_classes: int, d_model: int = 256,
                 n_heads: int = 8, n_layers: int = 4, ff_mult: int = 4,
                 dropout: float = 0.2, max_len: int = 256):
        super().__init__()
        self.config = dict(in_dim=in_dim, num_classes=num_classes, d_model=d_model,
                           n_heads=n_heads, n_layers=n_layers, ff_mult=ff_mult,
                           dropout=dropout, max_len=max_len)
        self.embed = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.cls, std=0.02)
        self.pos = SinusoidalPositionalEncoding(d_model, max_len + 1)
        self.layers = nn.ModuleList(
            EncoderLayer(d_model, n_heads, d_model * ff_mult, dropout) for _ in range(n_layers))
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, num_classes))

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        B = x.size(0)
        h = self.embed(x)
        h = torch.cat([self.cls.expand(B, -1, -1), h], dim=1)
        h = self.pos(h)
        pad = torch.cat([torch.zeros_like(pad_mask[:, :1]), pad_mask], dim=1)
        keep = (~pad)[:, None, None, :]
        for layer in self.layers:
            h = layer(h, keep)
        return self.head(self.norm(h[:, 0]))


def build_model(cfg: dict, in_dim: int, num_classes: int) -> SignTransformer:
    m = cfg.get("model", {})
    return SignTransformer(
        in_dim=in_dim, num_classes=num_classes,
        d_model=m.get("d_model", 256), n_heads=m.get("n_heads", 8),
        n_layers=m.get("n_layers", 4), ff_mult=m.get("ff_mult", 4),
        dropout=m.get("dropout", 0.2), max_len=cfg.get("data", {}).get("max_len", 64),
    )


def load_checkpoint(path: str, map_location: str = "cpu"):
    """Return (model in eval mode, labels list, full checkpoint dict)."""
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    model = SignTransformer(**ckpt["model_config"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt["labels"], ckpt
