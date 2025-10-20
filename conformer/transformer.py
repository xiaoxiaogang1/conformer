import math
from typing import Optional

import torch
from torch import nn, einsum
from einops import rearrange

# --------- helpers ---------

def exists(value) -> bool:
    return value is not None


def default(value, default_value):
    return value if exists(value) else default_value


# --------- building blocks ---------

class FeedForward(nn.Module):
    def __init__(self, dim: int, mult: int = 4, dropout: float = 0.0):
        super().__init__()
        inner = dim * mult
        self.net = nn.Sequential(
            nn.Linear(dim, inner),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(inner, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MultiHeadAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int = 8,
        dim_head: int = 64,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.heads = heads
        self.scale = dim_head ** -0.5
        inner = heads * dim_head

        self.to_q = nn.Linear(dim, inner, bias=False)
        self.to_kv = nn.Linear(dim, inner * 2, bias=False)
        self.to_out = nn.Sequential(nn.Linear(inner, dim), nn.Dropout(dropout))

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = self.heads
        q = self.to_q(x)
        context = default(context, x)
        k, v = self.to_kv(context).chunk(2, dim=-1)

        q, k, v = map(lambda t: rearrange(t, "b n (h d) -> b h n d", h=h), (q, k, v))

        dots = einsum("b h i d, b h j d -> b h i j", q, k) * self.scale

        if exists(mask) or exists(context_mask):
            b, i, device = x.shape[0], x.shape[-2], x.device
            mask = default(mask, torch.ones((b, i), device=device, dtype=torch.bool))
            context_mask = default(
                context_mask,
                torch.ones((context.shape[0], context.shape[-2]), device=device, dtype=torch.bool),
            )
            mask = rearrange(mask, "b i -> b 1 i 1") & rearrange(context_mask, "b j -> b 1 1 j")
            dots = dots.masked_fill(~mask, torch.finfo(dots.dtype).min)

        attn = dots.softmax(dim=-1)
        attn = self.dropout(attn)

        out = einsum("b h i j, b h j d -> b h i d", attn, v)
        out = rearrange(out, "b h n d -> b n (h d)")
        return self.to_out(out)


class PreNorm(nn.Module):
    def __init__(self, dim: int, fn: nn.Module) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        return self.fn(self.norm(x), **kwargs)


class TransformerEncoderLayer(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int = 8,
        dim_head: int = 64,
        ff_mult: int = 4,
        attn_dropout: float = 0.0,
        ff_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.attn = PreNorm(
            dim,
            MultiHeadAttention(dim=dim, heads=heads, dim_head=dim_head, dropout=attn_dropout),
        )
        self.ff = PreNorm(dim, FeedForward(dim=dim, mult=ff_mult, dropout=ff_dropout))

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = x + self.attn(x, mask=mask)
        x = x + self.ff(x)
        return x


class SinusoidalPositionalEmbedding(nn.Module):
    def __init__(self, dim: int, max_len: int = 10000) -> None:
        super().__init__()
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim))
        pe = torch.zeros(max_len, dim)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.shape[1]
        return x + self.pe[:n].unsqueeze(0).to(x)


class TransformerEncoder(nn.Module):
    def __init__(
        self,
        dim: int,
        depth: int,
        heads: int = 8,
        dim_head: int = 64,
        ff_mult: int = 4,
        attn_dropout: float = 0.0,
        ff_dropout: float = 0.0,
        use_positional_embedding: bool = True,
    ) -> None:
        super().__init__()
        self.pos_emb = SinusoidalPositionalEmbedding(dim) if use_positional_embedding else nn.Identity()
        self.layers = nn.ModuleList(
            [
                TransformerEncoderLayer(
                    dim=dim,
                    heads=heads,
                    dim_head=dim_head,
                    ff_mult=ff_mult,
                    attn_dropout=attn_dropout,
                    ff_dropout=ff_dropout,
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.pos_emb(x)
        for layer in self.layers:
            x = layer(x, mask=mask)
        return self.norm(x)
