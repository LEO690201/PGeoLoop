"""Minimal PyTorch implementation of the pretrained DVT denoiser block."""
from __future__ import annotations

import hashlib
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class DVTAttention(nn.Module):
    """State-dict-compatible attention used by timm's default ViT Block."""

    def __init__(self, dim: int = 768, num_heads: int = 12):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, tokens, channels = x.shape
        qkv = self.qkv(x).reshape(batch, tokens, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        if hasattr(F, "scaled_dot_product_attention"):
            x = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        else:
            q = q * (self.head_dim ** -0.5)
            weights = (q @ k.transpose(-2, -1)).softmax(dim=-1)
            x = weights @ v
        x = x.transpose(1, 2).reshape(batch, tokens, channels)
        return self.proj(x)


class DVTMLP(nn.Module):
    """The timm Mlp configuration used by DVT (ratio 4, GELU, zero dropout)."""

    def __init__(self, dim: int = 768):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim * 4)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(dim * 4, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class DVTBlock(nn.Module):
    """Pre-norm residual ViT block with DVT's exact parameter names."""

    def __init__(self, dim: int = 768):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = DVTAttention(dim, num_heads=dim // 64)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = DVTMLP(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class DVTFeatureDenoiser(nn.Module):
    """DVT's pretrained 37x37-position single block, without its frozen ViT wrapper."""

    def __init__(self, feat_dim: int = 768, grid_size: int = 37):
        super().__init__()
        self.grid_size = grid_size
        self.feat_dim = feat_dim
        self.pos_embed = nn.Parameter(torch.randn(1, grid_size * grid_size, feat_dim) * 0.02)
        self.denoiser = DVTBlock(feat_dim)

    def forward(self, features: torch.Tensor, grid_size: tuple[int, int]) -> torch.Tensor:
        if features.ndim != 3 or features.shape[-1] != self.feat_dim:
            raise ValueError(f"expected [batch, patches, {self.feat_dim}], got {tuple(features.shape)}")
        height, width = map(int, grid_size)
        if height * width != features.shape[1]:
            raise ValueError(f"grid {height}x{width} does not match {features.shape[1]} patch tokens")
        # Matches timm 1.0.7 resample_abs_pos_embed: bicubic, antialiased, no prefix tokens.
        pos = self.pos_embed.float().reshape(1, self.grid_size, self.grid_size, self.feat_dim)
        pos = pos.permute(0, 3, 1, 2)
        pos = F.interpolate(pos, size=(height, width), mode="bicubic", antialias=True)
        pos = pos.permute(0, 2, 3, 1).reshape(1, height * width, self.feat_dim)
        pos = pos.to(dtype=self.pos_embed.dtype)
        return self.denoiser(features + pos.to(dtype=features.dtype))


def load_dvt_feature_denoiser(
    checkpoint_path: str | Path,
    device: torch.device,
) -> tuple[DVTFeatureDenoiser, str]:
    checkpoint_path = Path(checkpoint_path)
    digest = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or "denoiser" not in checkpoint:
        raise ValueError("official DVT checkpoint must contain a 'denoiser' state dict")
    denoiser = DVTFeatureDenoiser()
    denoiser.load_state_dict(checkpoint["denoiser"], strict=True)
    return denoiser.to(device).eval(), digest
