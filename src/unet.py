"""Small U-Net for 64x64 images with sinusoidal time embedding (written from scratch).

Structure: conv_in -> [down stages] -> middle (res, attention, res) -> [up stages with skips] -> conv_out.
Every stage = ResBlock (+ self-attention at the chosen resolutions). The time step is injected into every
ResBlock through a learned projection of the embedding (added after the first convolution).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
        args = t.float()[:, None] * freqs[None]
        return torch.cat([args.sin(), args.cos()], dim=-1)


def _groups(ch: int) -> int:
    for g in (32, 16, 8, 4, 2, 1):
        if ch % g == 0:
            return g
    return 1


class ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int, tdim: int, dropout: float = 0.0):
        super().__init__()
        self.n1 = nn.GroupNorm(_groups(cin), cin)
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.t = nn.Linear(tdim, cout)
        self.n2 = nn.GroupNorm(_groups(cout), cout)
        self.drop = nn.Dropout(dropout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, emb):
        h = self.c1(F.silu(self.n1(x)))
        h = h + self.t(F.silu(emb))[:, :, None, None]
        h = self.c2(self.drop(F.silu(self.n2(h))))
        return h + self.skip(x)


class SelfAttention(nn.Module):
    def __init__(self, ch: int, heads: int = 4):
        super().__init__()
        self.heads = heads
        self.norm = nn.GroupNorm(_groups(ch), ch)
        self.qkv = nn.Conv2d(ch, ch * 3, 1)
        self.proj = nn.Conv2d(ch, ch, 1)

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, 3, self.heads, c // self.heads, h * w).unbind(1)
        out = F.scaled_dot_product_attention(q.transpose(-1, -2), k.transpose(-1, -2), v.transpose(-1, -2))
        out = out.transpose(-1, -2).reshape(b, c, h, w)
        return x + self.proj(out)


class Stage(nn.Module):
    def __init__(self, cin, cout, tdim, attn: bool, dropout: float):
        super().__init__()
        self.res = ResBlock(cin, cout, tdim, dropout)
        self.attn = SelfAttention(cout) if attn else nn.Identity()

    def forward(self, x, emb):
        return self.attn(self.res(x, emb))


class Down(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, stride=2, padding=1)

    def forward(self, x, emb):
        return self.conv(x)


class Up(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x, emb):
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


class UNet(nn.Module):
    def __init__(self, img_size: int = 64, in_ch: int = 3, base: int = 64, ch_mults=(1, 2, 2, 4),
                 num_res: int = 2, attn_resolutions=(16,), dropout: float = 0.0):
        super().__init__()
        tdim = base * 4
        self.base = base
        self.time_mlp = nn.Sequential(SinusoidalEmbedding(base), nn.Linear(base, tdim), nn.SiLU(), nn.Linear(tdim, tdim))
        self.conv_in = nn.Conv2d(in_ch, base, 3, padding=1)

        self.downs = nn.ModuleList()
        chans, ch, res = [base], base, img_size
        for i, m in enumerate(ch_mults):
            out = base * m
            for _ in range(num_res):
                self.downs.append(Stage(ch, out, tdim, res in attn_resolutions, dropout))
                ch = out
                chans.append(ch)
            if i != len(ch_mults) - 1:
                self.downs.append(Down(ch))
                chans.append(ch)
                res //= 2

        self.mid1 = Stage(ch, ch, tdim, True, dropout)
        self.mid2 = Stage(ch, ch, tdim, False, dropout)

        self.ups = nn.ModuleList()
        for i, m in reversed(list(enumerate(ch_mults))):
            out = base * m
            for _ in range(num_res + 1):
                self.ups.append(Stage(ch + chans.pop(), out, tdim, res in attn_resolutions, dropout))
                ch = out
            if i != 0:
                self.ups.append(Up(ch))
                res *= 2

        self.out = nn.Sequential(nn.GroupNorm(_groups(ch), ch), nn.SiLU(), nn.Conv2d(ch, in_ch, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        emb = self.time_mlp(t)
        h = self.conv_in(x)
        skips = [h]
        for layer in self.downs:
            h = layer(h, emb)
            skips.append(h)
        h = self.mid2(self.mid1(h, emb), emb)
        for layer in self.ups:
            if isinstance(layer, Stage):
                h = torch.cat([h, skips.pop()], dim=1)
            h = layer(h, emb)
        return self.out(h)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
